import torch
import torchvision
import torchvision.transforms as T
from PIL import Image, ImageDraw
from pathlib import Path

# -------- Config --------
MODEL_PATH = "fasterrcnn_flood_damage.pth"
IMAGE_PATH = "data/satellite_xview2/flood_subset/images"
OUTPUT_PATH = "prediction_output.png"

CLASS_NAMES = {
    1: "minor-damage",
    2: "major-damage",
    3: "destroyed"
}

DEVICE = torch.device("cpu")

# -------- Load Model --------
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
    in_features, 4
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# -------- Load Image --------
img_path = next(Path(IMAGE_PATH).glob("*.png"))
img = Image.open(img_path).convert("RGB")

transform = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor()
])

img_tensor = transform(img).unsqueeze(0).to(DEVICE)

# -------- Inference --------
with torch.no_grad():
    outputs = model(img_tensor)[0]

# -------- Visualization --------
draw = ImageDraw.Draw(img)

for box, label, score in zip(
    outputs["boxes"],
    outputs["labels"],
    outputs["scores"]
):
    if score < 0.5:
        continue

    x1, y1, x2, y2 = box.tolist()
    draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
    draw.text((x1, y1), CLASS_NAMES[label.item()], fill="red")

img.save(OUTPUT_PATH)
print("Prediction saved as", OUTPUT_PATH)

