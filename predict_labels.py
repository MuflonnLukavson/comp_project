# pseudo_label.py
from pathlib import Path
import json

import cv2, numpy as np
from ultralytics import YOLO, SAM

WEIGHTS = "runs/segment/runs_finetune/yolo26n-seg-11/weights/best.pt"  # your actual run folder
SRC     = Path("people_dataset")       # folder with the ~1000 images
OUT     = Path("pseudo_people")                 # labels/ and previews/ are created here
CONF, IMGSZ, CHUNK, MIN_BOX_IOU = 0.3, 800, 40, 0.6
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

det = YOLO(WEIGHTS)
sam = SAM("sam2.1_b.pt")                 # downloads on first use; use _t if memory is tight, _b for quality

(OUT / "labels").mkdir(parents=True, exist_ok=True)
(OUT / "previews").mkdir(exist_ok=True)
via_images = {}
via_image_ids = []

def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)

image_paths = sorted(
    path for path in SRC.iterdir()
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
)
for path in image_paths:
    image_size = path.stat().st_size
    image_id = f"{path.name}{image_size}"
    via_image_ids.append(image_id)

    r = det.predict(str(path), imgsz=IMGSZ, conf=CONF, max_det=300, device=0, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        via_images[image_id] = {
            "filename": path.name,
            "size": image_size,
            "regions": [],
            "file_attributes": {},
        }
        continue
    h, w = r.orig_shape
    boxes = r.boxes.xyxy.cpu().numpy()                   # pixel coords on the original image
    class_ids = r.boxes.cls.cpu().numpy().astype(int)
    yolo_polys = [p for p in r.masks.xy] if r.masks is not None else [None] * len(boxes)

    final = []                                           # list of polygons in pixels
    for i in range(0, len(boxes), CHUNK):                # chunking keeps VRAM low
        chunk = boxes[i:i + CHUNK]
        s = sam.predict(str(path), bboxes=chunk.tolist(), verbose=False)[0]
        for j, box in enumerate(chunk):
            poly = s.masks.xy[j] if s.masks is not None and j < len(s.masks.xy) else None
            ok = poly is not None and len(poly) >= 3
            if ok:                                       # reject SAM masks that wander outside the prompt
                sb = [poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()]
                ok = box_iou(sb, box) >= MIN_BOX_IOU
            final.append(poly if ok else yolo_polys[i + j])   # fall back to the YOLO mask

    lines = []
    via_regions = []
    for i, poly in enumerate(final):
        if poly is None or len(poly) < 3:
            continue
        pts = (poly / [w, h]).clip(0, 1).flatten()
        class_id = class_ids[i]
        class_name = det.names[class_id]
        lines.append(f"{class_id} " + " ".join(f"{v:.6f}" for v in pts))
        via_regions.append({
            "shape_attributes": {
                "name": "polygon",
                "all_points_x": poly[:, 0].round().astype(int).tolist(),
                "all_points_y": poly[:, 1].round().astype(int).tolist(),
            },
            "region_attributes": {"class": class_name},
        })
    (OUT / "labels" / f"{path.stem}.txt").write_text("\n".join(lines) + "\n")
    via_images[image_id] = {
        "filename": path.name,
        "size": image_size,
        "regions": via_regions,
        "file_attributes": {},
    }

    img = cv2.imread(str(path))                          # preview for a quick visual check
    for i, poly in enumerate(final):
        if poly is not None and len(poly) >= 3:
            color = (0, 165, 255) if det.names[class_ids[i]] == "volume" else (0, 255, 0)
            cv2.polylines(img, [poly.astype(np.int32)], True, color, 4)
    cv2.imwrite(str(OUT / "previews" / path.name), cv2.resize(img, None, fx=0.25, fy=0.25))
    print(path.name, len(lines), "holds")

via_project = {
    "_via_settings": {
        "project": {"name": "Pseudo labels", "vid": "0"}
    },
    "_via_img_metadata": via_images,
    "_via_attributes": {
        "file": {},
        "region": {
            "class": {
                "type": "text",
                "description": "Object class",
                "default_value": "hold",
                "options": {},
                "checkbox": {},
            }
        },
    },
    "_via_data_format_version": "2.0.10",
    "_via_image_id_list": via_image_ids,
}
(OUT / "labels" / "via_annotations.json").write_text(
    json.dumps(via_project, indent=2) + "\n"
)