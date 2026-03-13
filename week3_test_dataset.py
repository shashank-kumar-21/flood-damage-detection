from week3_dataset import FloodDamageDataset
import torchvision.transforms as T

dataset = FloodDamageDataset(
    "data/satellite_xview2/flood_subset",
    transforms=T.ToTensor()
)

img, target = dataset[0]

print("Image shape:", img.shape)
print("Boxes:", target["boxes"].shape)
print("Labels:", target["labels"].unique())
