import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path

CLASS_MAP = {
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3
}

class FloodDamageDataset(Dataset):
    def __init__(self, root_dir, transforms=None):
        self.root = Path(root_dir)
        self.img_dir = self.root / "images"
        self.ann_dir = self.root / "annotations"
        self.transforms = transforms

        self.images = sorted(self.img_dir.glob("*"))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        ann_path = self.ann_dir / f"{img_path.stem}.json"

        img = Image.open(img_path).convert("RGB")

        with open(ann_path, "r") as f:
            data = json.load(f)

        boxes = []
        labels = []

        for ann in data["annotations"]:
            boxes.append(ann["bbox"])
            labels.append(CLASS_MAP[ann["label"]])

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx])
        }

        if self.transforms:
            img = self.transforms(img)

        return img, target
