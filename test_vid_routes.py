import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

import group_routes_dinov2 as route_clustering

DEFAULT_HOLD_WEIGHTS = "runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt"


def synchronize_model(model):
	device = getattr(model, "device", None)
	if device is not None and str(device).startswith("cuda"):
		torch.cuda.synchronize(device)


def hold_polygons(hold_result):
	if hold_result.masks is None:
		return []
	return [p for p in hold_result.masks.xy if len(p) >= 3]


class StableRouteTracker:
	"""Keep hold identities and route colors stable across neighboring frames."""

	def __init__(
		self,
		max_hold_gap=30,
		max_route_gap=150,
		route_switch_frames=4,
		noise_grace_frames=5,
	):
		self.max_hold_gap = max_hold_gap
		self.max_route_gap = max_route_gap
		self.route_switch_frames = route_switch_frames
		self.noise_grace_frames = noise_grace_frames
		self.frame_index = 0
		self.next_hold_id = 0
		self.next_route_id = 0
		self.holds = {}
		self.routes = {}

	def update(self, polygons, group_ids, image_shape):
		self.frame_index += 1
		centers = np.asarray(
			[polygon.mean(axis=0) for polygon in polygons], dtype=np.float32
		).reshape(-1, 2)
		diagonal = float(np.hypot(image_shape[1], image_shape[0]))
		max_hold_distance = max(12.0, diagonal * 0.015)

		active_holds = {
			hold_id: data
			for hold_id, data in self.holds.items()
			if self.frame_index - data["last_seen"] <= self.max_hold_gap
		}
		self.holds = active_holds
		hold_ids = np.full(len(centers), -1, dtype=int)
		if centers.size and active_holds:
			previous_ids = list(active_holds)
			previous_centers = np.asarray(
				[active_holds[hold_id]["center"] for hold_id in previous_ids],
				dtype=np.float32,
			)
			costs = np.linalg.norm(
				centers[:, None, :] - previous_centers[None, :, :], axis=2
			)
			rows, columns = linear_sum_assignment(costs)
			for row, column in zip(rows, columns):
				if costs[row, column] <= max_hold_distance:
					hold_ids[row] = previous_ids[column]

		for index, hold_id in enumerate(hold_ids):
			if hold_id < 0:
				hold_id = self.next_hold_id
				self.next_hold_id += 1
				hold_ids[index] = hold_id
				self.holds[hold_id] = {
					"route_id": None,
					"pending_route_id": None,
					"pending_frames": 0,
					"noise_frames": 0,
				}
			self.holds[int(hold_id)].update(
				center=centers[index],
				last_seen=self.frame_index,
			)

		current_groups = {
			int(group_id): set(hold_ids[np.asarray(group_ids) == group_id].tolist())
			for group_id in np.unique(group_ids)
			if group_id >= 0
		}
		active_routes = {
			route_id: data
			for route_id, data in self.routes.items()
			if self.frame_index - data["last_seen"] <= self.max_route_gap
		}
		self.routes = active_routes
		previous_hold_routes = {
			hold_id: data.get("route_id") for hold_id, data in self.holds.items()
		}
		group_route_ids = {}
		if current_groups:
			current_labels = list(current_groups)
			previous_route_ids = list(active_routes)
			if previous_route_ids:
				scores = np.zeros(
					(len(current_labels), len(previous_route_ids)), dtype=np.float32
				)
				for row, label in enumerate(current_labels):
					members = current_groups[label]
					for column, route_id in enumerate(previous_route_ids):
						scores[row, column] = sum(
							previous_hold_routes.get(hold_id) == route_id
							for hold_id in members
						) / len(members)
				rows, columns = linear_sum_assignment(1.0 - scores)
				for row, column in zip(rows, columns):
					if scores[row, column] >= 0.2:
						group_route_ids[current_labels[row]] = previous_route_ids[column]

			for label in current_labels:
				if label not in group_route_ids:
					group_route_ids[label] = self.next_route_id
					self.next_route_id += 1

		output_route_ids = np.full(len(group_ids), -1, dtype=int)
		for index, group_id in enumerate(group_ids):
			hold_id = int(hold_ids[index])
			track = self.holds[hold_id]
			candidate_route = (
				group_route_ids.get(int(group_id)) if group_id >= 0 else None
			)
			current_route = track["route_id"]

			if candidate_route is None:
				track["noise_frames"] += 1
				track["pending_route_id"] = None
				track["pending_frames"] = 0
				if (
					current_route is not None
					and track["noise_frames"] <= self.noise_grace_frames
				):
					output_route_ids[index] = current_route
					self.routes[current_route] = {"last_seen": self.frame_index}
				else:
					track["route_id"] = None
				continue

			track["noise_frames"] = 0
			if current_route is None or candidate_route == current_route:
				track["route_id"] = candidate_route
				track["pending_route_id"] = None
				track["pending_frames"] = 0
			elif track["pending_route_id"] == candidate_route:
				track["pending_frames"] += 1
				if track["pending_frames"] >= self.route_switch_frames:
					track["route_id"] = candidate_route
					track["pending_route_id"] = None
					track["pending_frames"] = 0
			else:
				track["pending_route_id"] = candidate_route
				track["pending_frames"] = 1

			output_route_ids[index] = track["route_id"]
			if track["route_id"] is not None:
				self.routes[track["route_id"]] = {"last_seen": self.frame_index}

		return output_route_ids


def route_color(route_id):
	hue = int(((route_id * 0.618034) % 1.0) * 179)
	hsv = np.uint8([[[hue, 210, 235]]])
	return tuple(int(channel) for channel in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_routes(image, polygons, route_ids):
	output = image.copy()
	for polygon, route_id in zip(polygons, route_ids):
		points = np.rint(polygon).astype(np.int32)
		color = route_color(route_id) if route_id >= 0 else (120, 120, 120)
		cv2.polylines(output, [points], True, color, 2, cv2.LINE_AA)
		center = tuple(np.rint(polygon.mean(axis=0)).astype(int))
		cv2.circle(output, center, 4, color, -1, cv2.LINE_AA)
	return output


def parse_source(value):
	try:
		return int(value)
	except ValueError:
		return value


def main():
	parser = argparse.ArgumentParser(description="Real-time climbing hold route grouping.")
	parser.add_argument(
		"source", nargs="?", default="my_dataset/9IJ70QjQ.mp4",
		help="camera index or video file path (default: attached video)",
	)
	parser.add_argument(
		"--output", type=Path, default=None,
		help="save the annotated video to this MP4 path (disabled unless provided)",
	)
	parser.add_argument("--hold-weights", default=DEFAULT_HOLD_WEIGHTS)
	parser.add_argument("--imgsz", type=int, default=640)
	parser.add_argument(
		"--conf", type=float, default=0.3,
		help="hold detection confidence threshold",
	)
	parser.add_argument(
		"--device", default=None,
		help="DINOv2 device, e.g. cuda or cpu (default: automatic)",
	)
	parser.add_argument(
		"--no-dino", action="store_true",
		help="cluster using color and position only; skip DINOv2 model loading",
	)
	parser.add_argument(
		"--color-only", action="store_true",
		help="cluster using color only, without DINOv2 or spatial features",
	)
	args = parser.parse_args()

	hold_model = YOLO(args.hold_weights)
	device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
	dinov2_model = None
	use_dino = not (args.no_dino or args.color_only)
	if not use_dino:
		if args.color_only:
			print("Using color features only.")
		else:
			print("Using color and spatial features only.")
	else:
		print(f"Using DINOv2 device: {device}")
		dinov2_model = route_clustering.load_dinov2(device)

	source = parse_source(args.source)
	output_path = args.output
	if (
		output_path is not None
		and not isinstance(source, int)
		and Path(source).resolve() == output_path.resolve()
	):
		raise ValueError("Output video must not overwrite the input video")

	capture = cv2.VideoCapture(source)
	if not capture.isOpened():
		raise RuntimeError(f"Could not open video source: {args.source}")
	source_fps = capture.get(cv2.CAP_PROP_FPS)
	frame_duration_ms = 1000.0 / (source_fps if source_fps > 0 else 30.0)

	window_name = "Hold detection"
	video_writer = None
	route_tracker = StableRouteTracker()
	timing_totals = {
		"Frame capture": 0.0,
		"Hold model inference": 0.0,
		"Route grouping": 0.0,
		"Route drawing": 0.0,
		"Total frame processing": 0.0,
	}
	if output_path is not None:
		timing_totals["Video writing"] = 0.0
	frames_measured = 0
	try:
		while True:
			frame_started = time.perf_counter()
			stage_started = time.perf_counter()
			success, frame = capture.read()
			timing_totals["Frame capture"] += time.perf_counter() - stage_started
			if not success:
				break
			if output_path is not None and video_writer is None:
				output_path.parent.mkdir(parents=True, exist_ok=True)
				frame_height, frame_width = frame.shape[:2]
				fourcc = cv2.VideoWriter_fourcc(*"mp4v")
				output_fps = source_fps if source_fps > 0 else 30.0
				video_writer = cv2.VideoWriter(
					str(output_path), fourcc, output_fps, (frame_width, frame_height)
				)
				if not video_writer.isOpened():
					raise RuntimeError(f"Could not create output video: {output_path}")

			predict_options = {
				"imgsz": args.imgsz,
				"max_det": 300,
				"verbose": False,
			}
			synchronize_model(hold_model)
			stage_started = time.perf_counter()
			hold_result = hold_model.predict(
				frame, retina_masks=True, conf=args.conf, **predict_options
			)[0]
			synchronize_model(hold_model)
			timing_totals["Hold model inference"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			holds = hold_polygons(hold_result)
			group_ids = route_clustering.group_holds(
				frame, holds, dinov2_model, device,
				use_dino=use_dino,
				use_spatial=not args.color_only,
			)
			route_ids = route_tracker.update(holds, group_ids, frame.shape)
			timing_totals["Route grouping"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			output = draw_routes(frame, holds, route_ids)
			timing_totals["Route drawing"] += time.perf_counter() - stage_started

			processing_seconds = time.perf_counter() - frame_started
			timing_totals["Total frame processing"] += processing_seconds
			frames_measured += 1
			fps = 1.0 / max(processing_seconds, 1e-6)
			cv2.putText(
				output, f"FPS: {fps:.1f}", (20, 35),
				cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA,
			)
			if video_writer is not None:
				stage_started = time.perf_counter()
				video_writer.write(output)
				timing_totals["Video writing"] += time.perf_counter() - stage_started
			cv2.imshow(window_name, output)
			processing_ms = (time.perf_counter() - frame_started) * 1000
			wait_ms = max(1, round(frame_duration_ms - processing_ms))
			key = cv2.waitKey(wait_ms) & 0xFF
			if key == ord("q") or key == 27:
				break
	finally:
		capture.release()
		if video_writer is not None:
			video_writer.release()
			print(f"Saved processed video to {output_path}")
		cv2.destroyAllWindows()
		if frames_measured:
			print(f"Mean component times over {frames_measured} frames:")
			for component, total_seconds in timing_totals.items():
				mean_ms = total_seconds * 1000 / frames_measured
				print(f"  {component}: {mean_ms:.2f} ms")


if __name__ == "__main__":
	main()