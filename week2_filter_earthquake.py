import json
import shutil
from pathlib import Path

ROOT = Path("data/satellite_xview2")
IMG_DIR = ROOT / "train/images"
LBL_DIR = ROOT / "train/labels"

OUT_IMG = ROOT / "flood_subset/images"
OUT_ANN = ROOT / "flood_subset/annotations"

OUT_IMG.mkdir(parents=True, exist_ok=True)
OUT_ANN.mkdir(parents=True, exist_ok=True)

KEEP_DAMAGE = {"minor-damage", "major-damage", "destroyed"}
KEEP_DISASTER = {"flood", "flooding"}

kept_images = 0
kept_boxes = 0

for lbl_path in LBL_DIR.glob("*.json"):
    with open(lbl_path, "r") as f:
        data = json.load(f)

    meta = data.get("metadata", {})
    disaster_type = meta.get("disaster_type")

    if disaster_type not in KEEP_DISASTER:
        continue

    image_name = meta.get("img_name", "")
    if "post_disaster" not in image_name:
        continue

    # handle png/jpg mismatch
    image_path = IMG_DIR / image_name
    if not image_path.exists():
        image_path = IMG_DIR / image_name.replace(".png", ".jpg")
        if not image_path.exists():
            continue

    boxes = []

    features = data.get("features", {})
    for key in ["lng_lat", "xy"]:
        for feat in features.get(key, []):
            props = feat.get("properties", {})
            damage = props.get("subtype")

            if damage not in KEEP_DAMAGE:
                continue

            wkt = feat.get("wkt")
            if not wkt:
                continue

            coords = wkt.replace("POLYGON ((", "").replace("))", "")
            pts = [tuple(map(float, p.split())) for p in coords.split(",")]

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]

            boxes.append({
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "label": damage
            })

    if boxes:
        shutil.copy(image_path, OUT_IMG / image_path.name)
        with open(OUT_ANN / lbl_path.name, "w") as f:
            json.dump(
                {"image": image_path.name, "annotations": boxes},
                f,
                indent=2
            )

        kept_images += 1
        kept_boxes += len(boxes)

print("Kept images:", kept_images)
print("Total bounding boxes:", kept_boxes)
