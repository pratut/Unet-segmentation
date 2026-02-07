import segmentation_models_pytorch as smp
import torch

BACKBONE = "efficientnet-b1"  # backbone
ENCODER_WEIGHTS = "imagenet"
NUM_CLASSES = 21 # Updated to reflect 21 classes (0-20)

def get_device():
    """
    Safely get the device with runtime checks.
    Falls back to CPU if GPU is unavailable or lost.
    """
    if torch.cuda.is_available():
        try:
            # Try to create a tensor on GPU to verify it's working
            test_tensor = torch.zeros(1).cuda()
            del test_tensor
            torch.cuda.empty_cache()
            return torch.device("cuda:0")
        except (RuntimeError, torch.cuda.Error) as e:
            print(f"Warning: CUDA device is not available or has failed: {e}")
            print("Falling back to CPU.")
            return torch.device("cpu")
    return torch.device("cpu")

DEVICE = get_device()

model = smp.Unet(
    encoder_name=BACKBONE,
    encoder_weights=ENCODER_WEIGHTS,
    in_channels=3,
    classes=NUM_CLASSES,
)
# print(DEVICE)
# model = model.to(DEVICE)
# model_device = next(model.parameters()).device
# print(f"Model is on: {model_device}")


