# Course techniques vs additions

## Taken from the course (same patterns)
| Used in this project | Course source |
|---|---|
| `nn.Module` + `nn.Sequential`, `Conv2d`, `MaxPool2d`, `ReLU`, `Flatten`, `Linear` | torchvision_and_cnn (CNNModel), intro_to_pytorch_part3 |
| `nn.Dropout`; `weight_decay` of `Adam` | part 3 notebook (Dropout/`weight_decay` parameters); model_training_evaluation (Dropout and L2 ideas, shown in Keras) |
| custom `Dataset` (`__len__`, `__getitem__`), `DataLoader`, `num_workers=0` | intro_to_pytorch_part2, torchvision_and_cnn |
| `ImageFolder`, `random_split` with seeded `Generator`, `Subset` for a non-augmented copy | torchvision_and_cnn |
| `transforms.v2`: `ToImage`, `ToDtype`, `Resize`, `Normalize`, flips, `ColorJitter`, `Compose` | torchvision_and_cnn |
| `train_one_epoch` / `evaluate`, `model.train()` / `model.eval()`, `torch.no_grad()`, `argmax` | torchvision_and_cnn, part 3 |
| `CrossEntropyLoss` (with `weight`), `Adam`, raw logits + `softmax` only for confidence | torchvision_and_cnn |
| `state_dict` save / `load_state_dict(map_location=...)` | part 3 |
| device selection, `manual_seed`, train/validation/test discipline | DL_sec1, model_training_evaluation |
| per-class accuracy, showing confident predictions and wrong predictions | torchvision_and_cnn |

## Additions (not in the course) and why
| Addition | Where | Why needed |
|---|---|---|
| Confusion matrix, precision, recall, F1, classification report | `evaluation/metrics.py` | required by the project; implemented with `torch.bincount`, no sklearn |
| Pixel accuracy, per-class IoU, mean IoU, Dice | `evaluation/metrics.py` | standard segmentation metrics, computed from a pixel confusion matrix |
| U-Net: `ConvTranspose2d`, skip connections (`torch.cat`) | `segmentation/model.py` | the decoder must up-sample to give one label per pixel |
| `BatchNorm2d` in the U-Net blocks | `segmentation/model.py` | stabilises training of a 4-level network from scratch (mentioned in the course only as a next topic) |
| `CrossEntropyLoss(ignore_index=...)` | segmentation | LoveDA has unlabeled pixels (value 0); the parameter exists in the same loss used in the course |
| `torchvision.tv_tensors.Image / Mask` | `segmentation/dataset.py` | makes `transforms.v2` apply geometry to image and mask together and leave the mask out of colour transforms |
| `PIL.Image` resize | `segmentation/prepare_data.py`, inference | resizing files once; masks use NEAREST |
| ImageNet mean/std constants | `config.py` | the course names these for RGB images; `classification.eda` also measures the real EuroSAT values |
| Streamlit, pandas (installed with it) | `gui/app.py` | lightweight GUI, only for the interface |
| pytest | `tests/` | testing only |
| Keeping the best epoch by validation score | both `train.py` | simple version of early stopping (taught in Keras in the course) |

Not used: pretrained weights, ResNet/VGG, learning-rate schedulers, scikit-learn, albumentations.


Added after the audit (NOT in the course): soft Dice loss, cosine learning-rate schedule, mixed precision.
