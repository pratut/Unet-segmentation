import os
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2

# Path setup
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

CKPT_PATH = PROJECT_ROOT / "checkpoints_train6" / "best_model.pth"

if not CKPT_PATH.exists():
    raise FileNotFoundError(f"No checkpoint found at {CKPT_PATH}")


sys.path.append(str(PROJECT_ROOT))

# Imports from project
from dataset.dataset import (
    prepare_dataset,
    VOCSegmentationDataset,
    VOC_COLORMAP,
)
from model.model import model, DEVICE
from train.train_functions import compute_iou


RESULT_DIR = BASE_DIR / "test_results"
RESULT_DIR.mkdir(exist_ok=True)


CLASS_NAMES = [
    'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
    'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
    'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

# DataLoader
def get_test_dataloader(batch_size=1):
    pairs = prepare_dataset()

    train_size = int(0.8 * len(pairs))
    test_size = len(pairs) - train_size
    _, test_pairs = torch.utils.data.random_split(
        pairs, [train_size, test_size]
    )

    test_tf = A.Compose([
        A.Resize(224, 224),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])

    test_ds = VOCSegmentationDataset(test_pairs, transforms=test_tf)

    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

# Visualization helpers
def decode_segmap(mask, nc=21):
    label_colors = np.array(VOC_COLORMAP)
    r = np.zeros_like(mask, dtype=np.uint8)
    g = np.zeros_like(mask, dtype=np.uint8)
    b = np.zeros_like(mask, dtype=np.uint8)

    for l in range(nc):
        idx = mask == l
        r[idx] = label_colors[l, 0]
        g[idx] = label_colors[l, 1]
        b[idx] = label_colors[l, 2]

    return np.stack([r, g, b], axis=2)

def save_visual_comparison(img_tensor, mask_tensor, pred_tensor, idx):
    # Unnormalize image
    img = img_tensor.cpu().permute(1, 2, 0).numpy()
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)

    gt = decode_segmap(mask_tensor.cpu().numpy())
    pred = decode_segmap(torch.argmax(pred_tensor, dim=0).cpu().numpy())

    plt.figure(figsize=(15, 5))
    images = [img, gt, pred]
    titles = ["Original Image", "Ground Truth", "Prediction"]

    for i in range(3):
        plt.subplot(1, 3, i + 1)
        plt.imshow(images[i])
        plt.title(titles[i])
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"sample_{idx}.png")
    plt.close()

# Evaluation
def run_test():
    test_loader = get_test_dataloader(batch_size=8)

    model.to(DEVICE)
    checkpoint = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_iou = 0.0

    print(f"Evaluating on {len(test_loader.dataset)} images...")

    with torch.no_grad():
        for i, (images, masks) in enumerate(tqdm(test_loader)):
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            outputs = model(images)

            iou = compute_iou(outputs, masks)
            total_iou += iou

            # Save some samples
            if i < 5:
                for j in range(min(images.size(0), 3)):
                    save_visual_comparison(
                        images[j],
                        masks[j],
                        outputs[j],
                        f"{i}_{j}"
                    )

    mean_iou = total_iou / len(test_loader)

    print("\n------------------------------")
    print(" Final Test Results")
    print("------------------------------")
    print(f" Mean IoU: {mean_iou:.4f}")

# Entry point
if __name__ == "__main__":
    run_test()
