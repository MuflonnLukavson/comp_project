import argparse
import statistics
import time
from pathlib import Path

import torch
from ultralytics import YOLO


DEFAULT_WEIGHTS = "runs/segment/runs_finetune/yolo26n-seg-11/weights/best.pt"
DEFAULT_SOURCE = "my_dataset" 
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
	parser = argparse.ArgumentParser(description="Measure YOLO prediction latency.")
	parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Model weights path")
	parser.add_argument("--source", default=DEFAULT_SOURCE, help="Image file or directory")
	parser.add_argument("--imgsz", type=int, default=800, help="Prediction image size")
	parser.add_argument("--device", default=None, help="Inference device, e.g. 0 or cpu")
	parser.add_argument("--warmup", type=int, default=3, help="Warmup predictions (not timed)")
	parser.add_argument("--repeats", type=int, default=5, help="Timed predictions per image")
	return parser.parse_args()


def get_images(source):
	source_path = Path(source)
	if source_path.is_file():
		return [source_path]
	if source_path.is_dir():
		return sorted(
			path for path in source_path.iterdir()
			if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
		)
	raise FileNotFoundError(f"Image source does not exist: {source_path}")


def synchronize(device):
	if torch.cuda.is_available() and device != "cpu":
		torch.cuda.synchronize()


def main():
	args = parse_args()
	if args.warmup < 0 or args.repeats < 1:
		raise ValueError("--warmup must be non-negative and --repeats must be at least 1")

	images = get_images(args.source)
	if not images:
		raise FileNotFoundError(f"No supported images found in: {args.source}")

	model = YOLO(args.weights)
	predict_options = {"imgsz": args.imgsz, "verbose": False}
	if args.device is not None:
		predict_options["device"] = args.device

	for _ in range(args.warmup):
		model.predict(str(images[0]), **predict_options)
	synchronize(args.device)

	wall_times = []
	inference_times = []
	for image in images:
		for _ in range(args.repeats):
			synchronize(args.device)
			start = time.perf_counter()
			result = model.predict(str(image), **predict_options)[0]
			synchronize(args.device)
			wall_times.append(time.perf_counter() - start)
			inference_times.append(result.speed["inference"] / 1000)

	total_predictions = len(wall_times)
	wall_ms = [duration * 1000 for duration in wall_times]
	inference_ms = [duration * 1000 for duration in inference_times]
	print(f"Model: {args.weights}")
	print(f"Images: {len(images)} | Timed predictions: {total_predictions}")
	print(f"Wall time total: {sum(wall_times):.3f} s")
	print(
		"Wall time per prediction: "
		f"mean {statistics.mean(wall_ms):.2f} ms, "
		f"median {statistics.median(wall_ms):.2f} ms, "
		f"min {min(wall_ms):.2f} ms, max {max(wall_ms):.2f} ms"
	)
	print(
		"YOLO inference per image: "
		f"mean {statistics.mean(inference_ms):.2f} ms, "
		f"median {statistics.median(inference_ms):.2f} ms"
	)


if __name__ == "__main__":
	main()
