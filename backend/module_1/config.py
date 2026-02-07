# BACKBONE = "resnet34"
# BACKBONE = "efficientnet-b1"
BACKBONE = "resnet18"
ENCODER_WEIGHTS = "imagenet"
NUM_CLASSES = 21
DEVICE = "cpu"

MODEL_PATH = "/home/prastut/ekbana/prastut-bhattarai/UNet_image_segmentation/model_state/best_model.pth"


VOC_COLORMAP = [
    (0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0),
    (0, 0, 128), (128, 0, 128), (0, 128, 128), (128, 128, 128),
    (64, 0, 0), (192, 0, 0), (64, 128, 0), (192, 128, 0),
    (64, 0, 128), (192, 0, 128), (64, 128, 128), (192, 128, 128),
    (0, 64, 0), (128, 64, 0), (0, 192, 0), (128, 192, 0),
    (0, 64, 128)
]

VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "potted plant", "sheep", "sofa", "train", "tv/monitor"
]