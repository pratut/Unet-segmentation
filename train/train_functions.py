from tqdm import tqdm
import torch
import numpy as np
def compute_iou(outputs, targets, num_classes=21):
    """
    outputs: (N,C,H,W) logits
    targets: (N,H,W) long
    """
    preds = torch.argmax(outputs, dim=1)
    ious = []
    for cls in range(num_classes):
        pred_cls = (preds == cls)
        target_cls = (targets == cls)
        intersection = (pred_cls & target_cls).sum().item()
        union = (pred_cls | target_cls).sum().item()
        iou = intersection / union if union > 0 else float('nan')
        ious.append(iou)
    return np.nanmean(ious)
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0
    running_iou = 0
    for images, masks in tqdm(loader):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        running_iou += compute_iou(outputs, masks) * images.size(0)
    return running_loss/len(loader.dataset), running_iou/len(loader.dataset)
def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0
    running_iou = 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            running_loss += loss.item() * images.size(0)
            running_iou += compute_iou(outputs, masks) * images.size(0)
    return running_loss/len(loader.dataset), running_iou/len(loader.dataset)