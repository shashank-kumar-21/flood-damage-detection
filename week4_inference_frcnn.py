import torch
import torchvision
from torchvision.transforms import functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# -------- CONFIG --------
IMAGE_PATH = r"C:\Users\shash\OneDrive\Desktop\earthquake_ai_project\data\satellite_xview2\train\images\midwest-flooding_00000438_post_disaster.png"

SCORE_THRESH = 0.1
DEVICE = "cpu"

# -------- MODEL --------
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
    weights="DEFAULT"
)
model.to(DEVICE)
model.eval()

# -------- LOAD IMAGE --------
img = Image.open(IMAGE_PATH).convert("RGB")
img_tensor = F.to_tensor(img).to(DEVICE)

# -------- INFERENCE --------
with torch.no_grad():
    outputs = model([img_tensor])[0]

boxes = outputs["boxes"]
scores = outputs["scores"]

# -------- VISUALIZE --------
fig, ax = plt.subplots(1, figsize=(8, 8))
ax.imshow(img)

for box, score in zip(boxes, scores):
    if score < SCORE_THRESH:
        continue
    x1, y1, x2, y2 = box.tolist()
    rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor="red",
        facecolor="none"
    )
    ax.add_patch(rect)

plt.title("Faster R-CNN Predictions (Inference Only)")
plt.axis("off")
plt.show()

print("Detected boxes:", outputs["boxes"].shape)
print("Top scores:", outputs["scores"][:5])
print("Predicted labels:", outputs["labels"][:5])

