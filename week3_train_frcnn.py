import torch
import torchvision
from torch.utils.data import DataLoader
import torchvision.transforms as T

from week3_dataset import FloodDamageDataset, CLASS_MAP

# ---------- Config ----------
DATA_ROOT = "data/satellite_xview2/flood_subset"
NUM_CLASSES = len(CLASS_MAP) + 1  # +1 for background
BATCH_SIZE = 1
EPOCHS = 1
LR = 0.005
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Dataset ----------
def collate_fn(batch):
    return tuple(zip(*batch))

transform = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor()
])

dataset = FloodDamageDataset(
    DATA_ROOT,
    transforms=transform
)
from torch.utils.data import Subset

dataset = Subset(dataset, range(100))  # train on first 100 images


dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0
)

# ---------- Model ----------
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
in_features = model.roi_heads.box_predictor.cls_score.in_features

model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
    in_features,
    NUM_CLASSES
)

model.to(DEVICE)
model.rpn.pre_nms_top_n_train = 1000
model.rpn.post_nms_top_n_train = 500
model.rpn.pre_nms_top_n_test = 500
model.rpn.post_nms_top_n_test = 300

# ---------- Optimizer ----------
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(
    params,
    lr=LR,
    momentum=0.9,
    weight_decay=0.0005
)

# ---------- Training Loop ----------
print("Training on:", DEVICE)

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0

    for images, targets in dataloader:
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        epoch_loss += losses.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f}")

print("Training complete.")

torch.save(model.state_dict(), "fasterrcnn_flood_damage.pth")
print("Model saved as fasterrcnn_flood_damage.pth")