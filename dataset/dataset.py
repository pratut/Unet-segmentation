import os
import glob
import shutil
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import kagglehub


#  VOC Colormap 
VOC_COLORMAP = [
    (0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0),
    (0, 0, 128), (128, 0, 128), (0, 128, 128), (128, 128, 128),
    (64, 0, 0), (192, 0, 0), (64, 128, 0), (192, 128, 0),
    (64, 0, 128), (192, 0, 128), (64, 128, 128), (192, 128, 128),
    (0, 64, 0), (128, 64, 0), (0, 192, 0), (128, 192, 0),
    (0, 64, 128)
]

def mask_to_class(mask):
    mask = np.array(mask)
    label = np.zeros(mask.shape[:2], dtype=np.int64)
    for idx, color in enumerate(VOC_COLORMAP):
        matches = np.all(mask == color, axis=-1)
        label[matches] = idx
    return label

#  Dataset Class 
class VOCSegmentationDataset(Dataset):
    def __init__(self, pairs, transforms=None):
        self.pairs = pairs
        self.transforms = transforms

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("RGB"))
        mask = mask_to_class(mask)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask.long()

import os
import glob

def prepare_dataset(local_path=None):
    """
    Prepare VOC pairs from the already extracted dataset folder.
    Uses absolute path based on script location if local_path is None.
    """
    # Use script directory as base if path not provided
    if local_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        local_path = os.path.join(script_dir, "../data/pascal-voc-2012-dataset")

    # Correct inner VOC folder
    base_dir = os.path.join(local_path, "VOC2012_train_val", "VOC2012_train_val")
    image_dir = os.path.join(base_dir, "JPEGImages")
    mask_dir = os.path.join(base_dir, "SegmentationClass")
    split_file = os.path.join(base_dir, "ImageSets", "Segmentation", "trainval.txt")

    # Print paths for debugging
    # print("Looking for images in:", image_dir)
    # print("Looking for masks in:", mask_dir)
    # print("Using split file:", split_file)

    # Assertions
    assert os.path.isdir(image_dir), f"Missing images: {image_dir}"
    assert os.path.isdir(mask_dir), f"Missing masks: {mask_dir}"
    assert os.path.isfile(split_file), f"Missing split file: {split_file}"

    # Read split IDs
    with open(split_file) as f:
        ids = [line.strip() for line in f]

    # Build lookup tables
    images = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob(os.path.join(image_dir, "*.jpg"))}
    masks = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob(os.path.join(mask_dir, "*.png"))}

    # Pair images and masks
    pairs = [(images[i], masks[i]) for i in ids if i in images and i in masks]
    assert len(pairs) > 0, "No valid image-mask pairs found!"

    print(f"Found {len(pairs)} valid image-mask pairs.")
    return pairs






#  DataLoader Helper 
def get_dataloaders(batch_size=32, val_split=0.2, num_workers=2, pin_memory=True):
    pairs = prepare_dataset()

    train_pairs, val_pairs = train_test_split(pairs, test_size=val_split, random_state=42)

    # Transforms
    train_tf = A.Compose([
        A.Resize(256, 256),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.RandomCrop(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    val_tf = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    train_ds = VOCSegmentationDataset(train_pairs, transforms=train_tf)
    val_ds = VOCSegmentationDataset(val_pairs, transforms=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader

