from fastapi import APIRouter
from fastapi import FastAPI, UploadFile, File
import torch
import segmentation_models_pytorch as smp
import numpy as np
from PIL import Image
import io
from fastapi.responses import JSONResponse
from .config import DEVICE, NUM_CLASSES, BACKBONE, MODEL_PATH, VOC_CLASSES, VOC_COLORMAP
import base64


router = APIRouter(prefix="/predict", tags=["Segmentation"])

model = smp.Unet(
    encoder_name=BACKBONE,
    encoder_weights=None,  # loading trained weights
    in_channels=3,
    classes=NUM_CLASSES,
)

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()


def preprocess_image(image: Image.Image):
    image = image.resize((224, 224))  
    image = np.array(image).astype("float32") / 255.0
    image = image.transpose(2, 0, 1)  # HWC → CHW
    image = torch.tensor(image).unsqueeze(0)
    return image

@router.post("/")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    x = preprocess_image(image).to(DEVICE)

    with torch.no_grad():
        pred = model(x)
        # pred = torch.sigmoid(pred)  # (1, C, H, W)
        mask = torch.argmax(pred, dim=1)  # (1, H, W) → class index per pixel

    mask = mask.squeeze().cpu().numpy() # (H, W)
    # mask = (mask * 255).astype("uint8")
    mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for class_idx, color in enumerate(VOC_COLORMAP):
        mask_rgb[mask == class_idx] = color

    mask_image = Image.fromarray(mask_rgb) #model='L'
    buf = io.BytesIO()
    mask_image.save(buf, format="PNG")
    buf.seek(0)

    detected_classes = np.unique(mask)
    detected_class_names = [VOC_CLASSES[i] for i in detected_classes]
    mask_bytes = buf.getvalue()
    mask_base64 = base64.b64encode(mask_bytes).decode("utf-8")
    return JSONResponse({
        "mask": mask_base64,
        "classes": detected_class_names
    })
