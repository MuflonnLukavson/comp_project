from ultralytics import YOLO

from train import INITIAL_WEIGHTS

model = YOLO(str(INITIAL_WEIGHTS))

model.train(
    data='dataset_climb_inst/data.yaml',
    imgsz=800, batch=2, nbs=4,
    mask_ratio=8, workers=2, max_det=500,
    optimizer="AdamW", lr0=0.0005, lrf=0.05, cos_lr=True,
    warmup_epochs=3,
    epochs=50, patience=10,
    # Augmentation
    hsv_h=0.02, hsv_s=0.5, hsv_v=0.4,
    degrees=5, translate=0.1, scale=0.5, shear=2.0,
    perspective=0.0005,
    fliplr=0.5, flipud=0.0,
    mosaic=0.5, close_mosaic=15, mixup=0.0,
    erasing=0.3,
    device=0, project="runs_finetune",
    name="yolo26n-seg-people-13", seed=0,
)

# Evaluate the best checkpoint on the validation set
best_model = YOLO("runs_finetune/yolo26n-seg-people-13/weights/best.pt")

metrics = best_model.val(
    data='daset_climb_inst/data.yaml',
    imgsz=800,
    batch=2,
    device=0,
    plots=True,
)

print("\nValidation metrics:")
print(f"Box mAP50:       {metrics.box.map50:.4f}")
print(f"Box mAP50-95:    {metrics.box.map:.4f}")
print(f"Mask mAP50:      {metrics.seg.map50:.4f}")
print(f"Mask mAP50-95:   {metrics.seg.map:.4f}")