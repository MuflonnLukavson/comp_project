from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs/segment/runs_finetune/yolo26n-seg-11/weights/best.pt"
WEIGHTS = ROOT / "runs/segment/runs_finetune/yolo26n-seg-people-13-3/weights/best.pt"



DATA = ROOT / "dataset_climb_inst/data.yaml"

model = YOLO(str(WEIGHTS))
metrics = model.val(
    data=str(DATA),
    split="test",
    imgsz=640,
    batch=1,
    workers=2,
    conf=0.001,
    iou=0.7,
    max_det=300,
    device=0,
    project=str(ROOT / "runs/segment/test_results"),
    name="climb_inst-yolo26n-seg-people-13-3",
    plots=True,
    save_json=False,
)

print("\nTest-set metrics")
for label, key in (
    ("Box precision", "metrics/precision(B)"),
    ("Box recall", "metrics/recall(B)"),
    ("Box mAP50", "metrics/mAP50(B)"),
    ("Box mAP50-95", "metrics/mAP50-95(B)"),
    ("Mask precision", "metrics/precision(M)"),
    ("Mask recall", "metrics/recall(M)"),
    ("Mask mAP50", "metrics/mAP50(M)"),
    ("Mask mAP50-95", "metrics/mAP50-95(M)"),
):
    print(f"{label}: {metrics.results_dict[key]:.4f}")

print(
    "Inference speed: "
    f"{metrics.speed['inference']:.1f} ms/image"
)
