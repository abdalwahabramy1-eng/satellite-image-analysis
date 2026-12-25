# Intelligent Satellite Image Analysis System

One application, two deep learning tasks, written in the style of our PyTorch course notebooks:

| Task | Dataset | Models | Output |
|---|---|---|---|
| Classification (whole image) | EuroSAT RGB, 27,000 images 64x64, 10 classes | Model A: basic CNN, Model B: deeper CNN + Dropout + weight decay | class + confidence |
| Semantic segmentation (every pixel) | LoveDA, 0.3 m images (1024x1024, 256 crops from 512 tiles), 7 classes | lightweight U-Net from scratch | mask, overlay, pixel distribution |

**Status:** tested with synthetic data. The segmentation changes are described in `AUDIT_REPORT.md`;
they have not been trained on real LoveDA yet.

## 1. Installation (Windows PowerShell, Python 3.12)
```powershell
cd satellite_project
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
# if activation is blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest tests -q
```

## 2. Datasets
**EuroSAT (classification, about 90 MB)**
```
python -m classification.download_data
```
This uses `torchvision.datasets.EuroSAT(download=True)` and creates `data/eurosat/2750/<class>/*.jpg`.
Manual alternative: download `EuroSAT_RGB.zip` from https://zenodo.org/records/7711810 and extract it to `data/EuroSAT_RGB/`.

**LoveDA (segmentation)**: https://zenodo.org/records/5706578
```powershell
New-Item -ItemType Directory -Force data\loveda_raw
curl.exe -L -C - -o data\Train.zip "https://zenodo.org/records/5706578/files/Train.zip?download=1"
curl.exe -L -C - -o data\Val.zip "https://zenodo.org/records/5706578/files/Val.zip?download=1"
Expand-Archive data\Train.zip data\loveda_raw
Expand-Archive data\Val.zip data\loveda_raw
python -m segmentation.prepare_data              # 512 px tiles -> data\loveda_512
```
Expected: 2522 Train and 1669 Val pairs. Mask values: 0 = no-data (ignored), 1..7 = classes.
Licence: academic use only.

## 3. Run order

### Step A: diagnose your old checkpoint first
Copy your old `unet.pt` into `weights\`, then:
```powershell
python -m segmentation.prepare_data --size 256
python -m evaluation.diagnose --weights weights\unet.pt --data_dir data\loveda_256
python -m evaluation.evaluate_segmentation --weights weights\unet.pt --raw_dir data\loveda_raw --out_dir results\old_model
```

### Step B: train
```powershell
# Baseline (course U-Net, from scratch)
python -m segmentation.train --epochs 80 --batch_size 16 --run_name scratch
# Continue an interrupted run (same settings, plus --resume)
python -m segmentation.train --epochs 80 --batch_size 16 --resume weights\runs\scratch\last.pt
```
Options to try one at a time: `--dice_weight 0.5`, `--class_weights sqrt`, `--amp`.
Out of memory: use `--batch_size 8` or `4`, or add `--amp`. If the loss becomes NaN, remove `--amp`.

### Step C: evaluate and use
```powershell
python -m evaluation.evaluate_segmentation --weights weights\runs\scratch\best.pt --raw_dir data\loveda_raw --out_dir results\scratch
python -c "from PIL import Image; from inference.predict import *; from visualization.overlay import overlay_mask; r=predict_mask(load_unet(), Image.open('my_image.png')); Image.fromarray(overlay_mask(r['image'], r['mask'])).save('prediction.png')"
streamlit run gui\app.py
```
`load_unet()` and the GUI use `weights\unet.pt`, which is the LAST finished run. The GUI shows results from `results\segmentation`.
Choose between settings by validation mIoU, not by official Val, so official Val stays an honest final check.

### Classification
```powershell
python -m classification.eda
python -m classification.train --model basic --epochs 20
python -m classification.train --model improved --epochs 20
python -m evaluation.evaluate_classification
```

## 4. Project structure
```
config.py  utils.py            settings, seed, device
classification/  dataset.py models.py train.py eda.py download_data.py
segmentation/    prepare_data.py dataset.py model.py train.py
evaluation/      metrics.py evaluate_classification.py evaluate_segmentation.py diagnose.py
inference/       predict.py            (interface used by the GUI)
visualization/   plots.py overlay.py
gui/app.py       Streamlit application (5 pages)
tests/           synthetic-data tests for every module
data/ weights/ results/                 created by the scripts
docs/            COURSE_MAPPING.md REPORT_OUTLINE.md PRESENTATION_OUTLINE.md
TEAM_ROLES.md                           the 8 member modules and interfaces
```

## 5. Design decisions
* **Splits.** Classification: seeded `random_split` 70/15/15 on image indices; only training images are augmented.
  Segmentation: train/validation from the official Train split (contiguous id block per domain), final report on the
  official Val split (different districts).
* **Masks.** Geometric transforms are applied identically to image and mask; Normalize and ColorJitter never touch the mask;
  masks are resized with nearest-neighbour so class ids stay valid.
* **Loss.** `CrossEntropyLoss` with `ignore_index` for no-data pixels and optional square-root class weights
  (`--class_weights sqrt`) and optional Dice loss (`--dice_weight`).
* **No pretrained models** are used. Everything is trained from scratch.

## 6. Testing
`python -m pytest tests -q` checks shapes, the split without overlap, pairing and mask handling, flip consistency of image and mask,
metric formulas against hand-computed values, weight save/load, clear errors for missing weights, a short training run that lowers the loss,
and that every GUI page renders. These tests use random synthetic images: they prove the code works, not that the models are accurate.
