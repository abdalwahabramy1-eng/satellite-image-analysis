# Work distribution (8 members)

## Shared interfaces (agreed first, so everyone can work in parallel)
| Interface | Defined in | Contract |
|---|---|---|
| `config.py` | Member 8 owns, all read | paths, class names, sizes, weight file names. Change only by agreement. |
| `get_dataloaders(data_dir, batch_size, seed)` | `classification/dataset.py` | returns `train_loader, validation_loader, test_loader, class_names`; batches `(N,3,64,64) float, (N,) long` |
| `build_classifier(name)` | `classification/models.py` | `'basic'`/`'improved'` -> `nn.Module`, input `(N,3,64,64)`, output logits `(N,10)` |
| `get_segmentation_dataloaders(data_dir, batch_size, seed)` | `segmentation/dataset.py` | returns `train, validation, test` loaders; batches `(N,3,256,256) float, (N,256,256) long`, ids 0..6, 255 = ignore |
| `UNet()` | `segmentation/model.py` | input `(N,3,H,W)`, H and W divisible by 16, output logits `(N,7,H,W)` |
| weight files | `config.py` | `weights/classifier_basic.pt`, `weights/classifier_improved.pt`, `weights/unet.pt` (state_dict only) |
| `history_*.json` | train scripts | lists per epoch, read by Member 6 |
| `load_classifier / predict_class / load_unet / predict_mask` | `inference/predict.py` | dictionaries described in the file; Member 7 calls only these |

## Members
| # | Role | Files | Input | Output | Main functions/classes | Depends on |
|---|---|---|---|---|---|---|
| 1 | Classification dataset and EDA | `classification/eda.py`, `classification/download_data.py`, `docs/` dataset section | EuroSAT download | class distribution plot, sample grid, `dataset_stats.json`, written dataset description (source, 10 classes, licence) | `class_counts`, `compute_mean_std`, `main` | none |
| 2 | Classification preprocessing and pipeline | `classification/dataset.py`, `tests/test_classification.py` (data tests) | EuroSAT folder | the three loaders, transforms, leak-free split | `get_train_transform`, `get_eval_transform`, `get_dataloaders`, `find_eurosat_root` | 1 (data present) |
| 3 | Classification models and training | `classification/models.py`, `classification/train.py` | loaders | `weights/classifier_*.pt`, `history_*.json`; hyper-parameter experiments (lr, dropout, weight decay, epochs) with a written comparison A vs B | `BasicCNN`, `ImprovedCNN`, `build_classifier`, `train_one_epoch`, `evaluate` | 2 |
| 4 | Segmentation dataset and preprocessing | `segmentation/prepare_data.py`, `segmentation/dataset.py`, dataset section of the report | LoveDA zips | `data/loveda_512`, `dataset_info.json`, loaders, verification that images and masks match, sample figure of image + mask | `find_pairs`, `prepare_split`, `SegmentationDataset`, `get_segmentation_dataloaders`, `class_pixel_counts` | none |
| 5 | U-Net and its training | `segmentation/model.py`, `segmentation/train.py` | segmentation loaders | `weights/unet.pt`, `history_unet.json`; experiments with/without class weights, base channels, learning rate | `DoubleConv`, `UNet`, `train_one_epoch`, `evaluate` | 4, 6 (metrics) |
| 6 | Evaluation and visualization | `evaluation/*.py`, `visualization/*.py`, `tests/test_metrics.py` | weights + test loaders + histories | `results/`: metrics JSON, reports, confusion matrices, curves, prediction/error figures, IoU/Dice, comparison, written error analysis | `confusion_matrix`, `classification_metrics`, `segmentation_metrics`, `plot_*`, `colorize_mask` | 3, 5 |
| 7 | GUI | `gui/app.py`, `tests/test_gui.py` | `inference/predict.py`, `results/` | the 5-page app (dashboard, classification, segmentation, model information, evaluation) | `page_*` functions | 3, 5, 6, 8 |
| 8 | Integration, tests, documentation | `config.py`, `utils.py`, `inference/predict.py`, `tests/conftest.py`, `tests/test_inference.py`, `README.md`, `docs/` | everything | working install from the README on a clean machine, passing tests, final report, slides | `load_classifier`, `predict_class`, `load_unet`, `predict_mask` | all |

**Balance.** Members 1 and 2 have small code but must do dataset research and the written analysis; Member 4 has the hardest data work
(LoveDA download and pairing); Members 3 and 5 own the training experiments (hours of GPU time each); Member 6 owns all metrics and
figures. Members 1 and 2 should also help with the report and with running experiments on their own laptops.
**Training order** on a single GPU: Member 3 (basic, improved), then Member 5 (U-Net), then Member 6 evaluates.
