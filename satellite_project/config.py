"""Central settings shared by every module (paths, sizes, class names, seed).

Every path is built from this file's location, so no absolute path is hard-coded.
"""
from pathlib import Path

SEED = 42

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
WEIGHTS_DIR = ROOT_DIR / "weights"
RESULTS_DIR = ROOT_DIR / "results"
CLS_RESULTS_DIR = RESULTS_DIR / "classification"
SEG_RESULTS_DIR = RESULTS_DIR / "segmentation"

# ---------------------------------------------------------------- classification
# ImageFolder sorts class folders alphabetically, so this list is also the label order.
EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
# Folders where the EuroSAT RGB images may end up after downloading (see README).
EUROSAT_CANDIDATE_DIRS = [
    DATA_DIR / "eurosat" / "2750",        # torchvision.datasets.EuroSAT(download=True)
    DATA_DIR / "EuroSAT_RGB",             # manual download from Zenodo
    DATA_DIR / "eurosat" / "EuroSAT_RGB",
]
CLS_IMAGE_SIZE = 64
CLS_BATCH_SIZE = 64
CLS_TRAIN_FRACTION = 0.70
CLS_VALIDATION_FRACTION = 0.15            # the rest (15%) is the test set
CLASSIFIER_NAMES = ["basic", "improved"]
CLASSIFIER_WEIGHTS = {
    "basic": WEIGHTS_DIR / "classifier_basic.pt",
    "improved": WEIGHTS_DIR / "classifier_improved.pt",
}

# ---------------------------------------------------------------- segmentation
LOVEDA_RAW_DIR = DATA_DIR / "loveda_raw"      # extracted Zenodo zips (Train/, Val/)
SEG_TILE_SIZE = 512                           # prepared tiles (2x downscale of the 1024 originals)
LOVEDA_DIR = DATA_DIR / f"loveda_{SEG_TILE_SIZE}"   # output of segmentation/prepare_data.py
SEG_IMAGE_SIZE = 256                          # training crop fed to the network
SEG_BATCH_SIZE = 16
SEG_EVAL_BATCH_SIZE = 4                       # whole 512 tiles, no gradients
SEG_SCALE_RANGE = (0.75, 1.5)                 # random-scale augmentation
SEG_BASE_CHANNELS = 16
SEG_VALIDATION_FRACTION = 0.15                # taken from the official Train split
IGNORE_INDEX = 255                            # pixels with no label (LoveDA value 0)
# LoveDA mask values are 0 = no-data, 1..7 = classes below. We shift them to 0..6.
SEG_CLASS_NAMES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
SEG_NUM_CLASSES = len(SEG_CLASS_NAMES)
SEG_COLORS = [
    (150, 150, 150),   # background
    (230, 40, 40),     # building
    (250, 220, 60),    # road
    (40, 110, 230),    # water
    (160, 110, 60),    # barren
    (20, 120, 40),     # forest
    (140, 220, 90),    # agriculture
]
UNET_WEIGHTS = WEIGHTS_DIR / "unet.pt"

# ImageNet statistics, mentioned in the course as the usual RGB values.
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
