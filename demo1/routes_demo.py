import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from ultralytics import YOLO

from group_routes import group_holds_by_color_and_position

DEFAULT_HOLD_WEIGHTS = "runs/segment/runs_finetune/yolo26n-seg-12/weights/best.pt"


def synchronize_model(model):
	device = getattr(model, "device", None)
	if device is not None and str(device).startswith("cuda"):
		torch.cuda.synchronize(device)


def hold_polygons(hold_result):
	if hold_result.masks is None:
		return []
	return [p for p in hold_result.masks.xy if len(p) >= 3]


def draw_route_trees(image, polygons, group_ids):
	output = image.copy()
	centers = [polygon.mean(axis=0) for polygon in polygons]

	for group_id in np.unique(group_ids):
		if group_id < 0:
			continue
		members = np.flatnonzero(group_ids == group_id)
		if len(members) < 2:
			continue
		group_centers = np.asarray([centers[index] for index in members])
		tree = minimum_spanning_tree(cdist(group_centers, group_centers)).tocoo()
		for start, end in zip(tree.row, tree.col):
			start_point = tuple(np.rint(group_centers[start]).astype(int))
			end_point = tuple(np.rint(group_centers[end]).astype(int))
			cv2.line(output, start_point, end_point, (245, 245, 245), 1, cv2.LINE_AA)

	for polygon, center in zip(polygons, centers):
		points = np.rint(polygon).astype(np.int32)
		cv2.polylines(output, [points], True, (110, 110, 110), 1, cv2.LINE_AA)
		center_point = tuple(np.rint(center).astype(int))
		cv2.circle(output, center_point, 7, (0, 0, 0), -1, cv2.LINE_AA)
		cv2.circle(output, center_point, 4, (255, 255, 255), -1, cv2.LINE_AA)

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
	args = parser.parse_args()

	hold_model = YOLO(args.hold_weights)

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
			_, group_ids = group_holds_by_color_and_position(frame, holds)
			timing_totals["Route grouping"] += time.perf_counter() - stage_started

			stage_started = time.perf_counter()
			output = draw_route_trees(frame, holds, group_ids)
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