import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from reachability.inverse_kinematics import ClimbingIK

DEFAULT_HOLD_WEIGHTS = "runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt"
DEFAULT_POSE_WEIGHTS = "yolo11n-pose.pt"

COLOR_HAND = (0, 255, 0)      # reachable by at least one hand (BGR)
COLOR_NONE = (0, 0, 255)      # out of reach for every visible limb
COLOR_NO_POSE = (0, 165, 255)  # orange when there is no reliable pose


def synchronize_model(model):
	device = getattr(model, "device", None)
	if device is not None and str(device).startswith("cuda"):
		torch.cuda.synchronize(device)


def hold_polygons(hold_result):
	if hold_result.masks is None:
		return []
	return [p for p in hold_result.masks.xy if len(p) >= 3]


def closest_point_on_polygon(point, polygon):
	point = np.asarray(point, dtype=float)
	polygon = np.asarray(polygon, dtype=float)
	edges = np.roll(polygon, -1, axis=0) - polygon
	offsets = point - polygon
	length_squared = np.einsum("ij,ij->i", edges, edges)
	projections = np.divide(
		np.einsum("ij,ij->i", offsets, edges),
		length_squared,
		out=np.zeros(len(edges)),
		where=length_squared > 1e-8,
	)
	projections = np.clip(projections, 0.0, 1.0)
	closest_points = polygon + projections[:, None] * edges
	distances = np.linalg.norm(closest_points - point, axis=1)
	return closest_points[np.argmin(distances)]


def compute_reach(holds, pose_result, tolerance):
	"""Return inverse-kinematics reachability per hand and hold, or None without a usable pose."""
	keypoints = pose_result.keypoints
	if not holds or keypoints is None or len(keypoints) == 0:
		return None
	kxy = keypoints.xy.cpu().numpy()
	kconf = keypoints.conf.cpu().numpy() if keypoints.conf is not None else np.ones(kxy.shape[:2])
	person = int(np.argmax(kconf.sum(axis=1)))
	required = slice(5, 17)
	if (
		not np.isfinite(kxy[person, required]).all()
		or not np.isfinite(kconf[person, required]).all()
		or np.any(kconf[person, required] < 0.3)
	):
		return None

	ik = ClimbingIK(kxy[person])
	reachable = {
		"left_hand": np.zeros(len(holds), dtype=bool),
		"right_hand": np.zeros(len(holds), dtype=bool),
	}
	for hold_index, polygon in enumerate(holds):
		for side, wrist_index in (("left", 9), ("right", 10)):
			target = closest_point_on_polygon(kxy[person, wrist_index], polygon)
			result = ik.check_reachability(target, side=side, tolerance=tolerance)
			reachable[f"{side}_hand"][hold_index] = result["reachable"]
	return reachable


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


def draw_holds(output, holds, slack, no_pose):
	hand = np.zeros(len(holds), bool)
	for name, values in slack.items():
		if values is None:
			continue
		if "hand" in name:
			hand |= values

	for i, polygon in enumerate(holds):
		if no_pose:
			color = COLOR_NO_POSE
		elif hand[i]:
			color = COLOR_HAND
		else:
			color = COLOR_NONE
		points = polygon.astype(np.int32)
		center = points.mean(axis=0).astype(int)
		cv2.polylines(output, [points], True, color, 3)
		cv2.circle(output, tuple(int(v) for v in center), 5, color, -1)

	if slack:
		for row, (text, color) in enumerate((
			("hand reachable (IK)", COLOR_HAND), ("unreachable", COLOR_NONE),
		)):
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
	parser = argparse.ArgumentParser(description="Climbing hold detection with inverse-kinematics reachability.")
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
		"--ik-tolerance", type=float, default=5.0,
		help="maximum positional error in pixels accepted by the inverse-kinematics solver",
	)
	args = parser.parse_args()

	hold_model = YOLO(args.hold_weights)
	pose_model = YOLO(args.pose_weights)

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
			slack = compute_reach(holds, pose_result, args.ik_tolerance)
			no_pose = slack is None
			if slack is None:
				slack = {}
			timing_totals["Reachability"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			hide_head_keypoints_for_plot(pose_result)
			output = pose_result.plot(img=frame.copy(), boxes=False)
			timing_totals["Pose rendering"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			draw_holds(output, holds, slack, no_pose)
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