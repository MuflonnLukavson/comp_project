import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from reachability.reach import LimbTracker, hold_geometry, pick_person, reachable_holds

DEFAULT_HOLD_WEIGHTS = "runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt"
DEFAULT_POSE_WEIGHTS = "yolo11n-pose.pt"

COLOR_HAND = (0, 255, 0)      # reachable by at least one hand (BGR)
COLOR_NONE = (0, 0, 255)      # out of reach for both hands
COLOR_NO_PERSON = (0, 165, 255)  # orange when no person is detected


def synchronize_model(model):
	device = getattr(model, "device", None)
	if device is not None and str(device).startswith("cuda"):
		torch.cuda.synchronize(device)


def hold_polygons(hold_result):
	if hold_result.masks is None:
		return []
	return [p for p in hold_result.masks.xy if len(p) >= 3]


def compute_reach(holds, pose_result, tracker, margin):
	"""Per-limb normalised slack arrays (one value per hold); empty dict if no person or no holds."""
	keypoints = pose_result.keypoints
	if not holds or keypoints is None or len(keypoints) == 0:
		return {}
	kxy = keypoints.xy.cpu().numpy()
	kconf = keypoints.conf.cpu().numpy() if keypoints.conf is not None else np.ones(kxy.shape[:2])
	person = pick_person(kxy, kconf)
	if person is None:
		return {}
	tracker.update(kxy[person], kconf[person])
	centroids, radii = hold_geometry(holds)
	return reachable_holds(kxy[person], kconf[person], centroids, radii, tracker, margin=margin)


def hide_head_keypoints_for_plot(pose_result):
	keypoints = pose_result.keypoints
	if keypoints is None or len(keypoints) == 0:
		return
	data = keypoints.data.clone()
	if data.shape[-1] >= 3:
		data[:, :5, 2] = 0
	else:
		data[:, :5, :2] = 0
	keypoints.data = data


def draw_holds(output, holds, slack, no_person):
	hand = np.zeros(len(holds), bool)
	for values in slack.values():
		if values is None:
			continue
		hand |= values >= 0

	for i, polygon in enumerate(holds):
		if no_person:
			color = COLOR_NO_PERSON
		elif hand[i]:
			color = COLOR_HAND
		else:
			color = COLOR_NONE
		points = polygon.astype(np.int32)
		center = points.mean(axis=0).astype(int)
		cv2.polylines(output, [points], True, color, 3)
		cv2.circle(output, tuple(int(v) for v in center), 5, color, -1)

	if slack:
		for row, (text, color) in enumerate((("hand reach", COLOR_HAND), ("out of hand reach", COLOR_NONE))):
			cv2.putText(
				output, text, (20, 70 + 28 * row),
				cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
			)


def parse_source(value):
	try:
		return int(value)
	except ValueError:
		return value


def main():
	parser = argparse.ArgumentParser(description="Real-time climbing hold detection with reachability.")
	parser.add_argument(
		"source", nargs="?", default="my_dataset/9IJ70QjQ.mp4",
		help="camera index or video file path (default: attached video)",
	)
	parser.add_argument(
		"--output", type=Path, default=None,
		help="save the annotated video to this MP4 path (disabled unless provided)",
	)
	parser.add_argument("--hold-weights", default=DEFAULT_HOLD_WEIGHTS)
	parser.add_argument("--pose-weights", default=DEFAULT_POSE_WEIGHTS)
	parser.add_argument("--imgsz", type=int, default=640)
	parser.add_argument(
		"--conf", type=float, default=0.3,
		help="confidence threshold for holds and, unless overridden, pose",
	)
	parser.add_argument(
		"--pose-conf", type=float, default=None,
		help="pose confidence threshold (defaults to --conf)",
	)
	parser.add_argument(
		"--margin", type=float, default=1.15,
		help="reach multiplier: 1.0 = shoulder stays put, larger allows leaning and shifting",
	)
	args = parser.parse_args()

	hold_model = YOLO(args.hold_weights)
	pose_model = YOLO(args.pose_weights)
	tracker = LimbTracker()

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
	timing_totals = {
		"Frame capture": 0.0,
		"Hold model inference": 0.0,
		"Pose model inference": 0.0,
		"Reachability": 0.0,
		"Pose rendering": 0.0,
		"Hold drawing": 0.0,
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

			synchronize_model(pose_model)
			stage_started = time.perf_counter()
			pose_conf = args.conf if args.pose_conf is None else args.pose_conf
			pose_result = pose_model.predict(
				frame, conf=pose_conf, **predict_options
			)[0]
			synchronize_model(pose_model)
			timing_totals["Pose model inference"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			holds = hold_polygons(hold_result)
			keypoints = pose_result.keypoints
			no_person = keypoints is None or len(keypoints) == 0
			slack = compute_reach(holds, pose_result, tracker, args.margin)
			timing_totals["Reachability"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			hide_head_keypoints_for_plot(pose_result)
			output = pose_result.plot(img=frame.copy(), boxes=False)
			timing_totals["Pose rendering"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			draw_holds(output, holds, slack, no_person)
			timing_totals["Hold drawing"] += time.perf_counter() - stage_started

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