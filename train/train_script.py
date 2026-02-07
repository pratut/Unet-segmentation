import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset.dataset import get_dataloaders
from model.model import model, DEVICE
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
import segmentation_models_pytorch as smp
from train_functions import train_epoch, validate_epoch, compute_iou
import torch 

from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/unet_voc_experiment')

train_loader, val_loader = get_dataloaders(batch_size=64)
model = model.to(DEVICE)


# imgs, masks = next(iter(train_loader))
# print(imgs.shape)   # [B, 3, 224, 224]
# print(masks.shape)  # [B, 224, 224]
# print(masks.max())  # 20
model_device = next(model.parameters()).device
print(f"Model is on: {model_device}")


# Freeze encoder for initial training
for param in model.encoder.parameters():
    param.requires_grad = False


optimizer = optim.Adam(model.parameters(), lr=1e-3)
dice_loss = smp.losses.DiceLoss(mode='multiclass')
ce_loss = nn.CrossEntropyLoss()
def criterion(outputs, targets):
    return dice_loss(outputs, targets) + ce_loss(outputs, targets)


EPOCHS = 100
train_losses, val_losses = [], []
train_ious, val_ious = [], []
CHECKPOINT_DIR = "./checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
def save_checkpoint(model, optimizer, epoch, path="checkpoint.pth"):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, path)

def load_checkpoint(model, optimizer, path="checkpoint.pth"):
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch']


for epoch in range(EPOCHS):
    train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
    val_loss, val_iou = validate_epoch(model, val_loader, criterion, DEVICE)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_ious.append(train_iou)
    val_ious.append(val_iou)

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Train Loss: {train_loss:.4f} IoU: {train_iou:.4f} | "
          f"Val Loss: {val_loss:.4f} IoU: {val_iou:.4f}")

    if (epoch + 1) % 10 == 0:
        save_checkpoint(model, optimizer, epoch, path=f"{CHECKPOINT_DIR}/checkpoint_epoch{epoch+1}.pth")


    writer.add_scalars('Loss', {'Train': train_loss, 'Validation': val_loss}, epoch)
    writer.add_scalars('IoU', {'Train': train_iou, 'Validation': val_iou}, epoch)
    writer.flush()
