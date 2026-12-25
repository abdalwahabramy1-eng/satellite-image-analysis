# Segmentation audit: LoveDA U-Net

## Verdict
No bug was found in mask encoding, class mapping, ignore handling, image/mask alignment or the metric
formulas. The confusion matrix in metrics_unet.json reproduces pixel accuracy 53.49% and mIoU 34.63%.

The gap is mainly an evaluation-design problem plus a weak training setup:
1. Validation was a random split of Train tiles, so it came from the same districts as training.
   The official Val split comes from different districts (LoveDA paper, section 3.1 and table 8:
   https://arxiv.org/pdf/2110.08733v5). Validation therefore did not measure generalization,
   and was also used to pick the best epoch.
2. The model (1.94 M parameters, from scratch), 4x downscaling (0.3 m to 1.2 m per pixel) and light
   augmentation (flips, brightness, contrast) limit transfer to new districts.

How much each factor contributes is NOT measured. `evaluation.diagnose` measures part of it on your data.

## Evidence from your files
| Run | Internal val mIoU | Official Val mIoU |
|---|---|---|
| Batch 8 (your figure) | 54.25% | 38.34% |
| Batch 16 (best in curve, about 53%; metrics_unet.json) | ~53% | 34.63% |

This assumes metrics_unet.json comes from the batch-16 run. Two single runs cannot show that batch 16 is worse.
Official Val pixels: background recall 55.6%; building precision 31.6% (predicted 18.6% of pixels, truth 7.2%);
agriculture recall 44.6%, with 9.5 M agriculture pixels predicted as background; barren recall 24.5%.

## Findings and changes
| # | Where | Problem and effect | Change |
|---|---|---|---|
| 1 | segmentation/dataset.py | Random tile split: optimistic validation and model selection | Contiguous block of ids per domain held out (`--split random` reproduces the old one). Assumes neighbouring ids are neighbouring places; still the same districts, so still optimistic |
| 2 | prepare_data.py, dataset.py | One fixed 256 px view of each 1024 tile: small roads and buildings lose detail | Tiles stored at 512; random-scale 256 crops; validation on whole tiles |
| 3 | dataset.py | Weak augmentation | Random scale, 90 degree rotation, stronger colour jitter |
| 4 | train.py | Square-root class weights on by default; may add to building over-prediction (hypothesis) | Default off; `--class_weights sqrt` to compare |
| 5 | train.py | Fixed learning rate; noisy validation curve | Warm-up and cosine decay, gradient clipping, NaN check |
| 6 | train.py, evaluate | Val loss was class-weighted, test loss was not (0.73 and 1.40 are not comparable) | Both are unweighted CE per labelled pixel |
| 7 | train.py, evaluate | Each run overwrote weights, history and metrics | Run folders, timestamped backups, `--resume` |
| 8 | evaluate_segmentation.py | Scored only on downscaled masks; no Urban/Rural figures; samples only from the first (Rural) files | `--raw_dir` scores on 1024 masks; per-domain results and samples |

Checked and left alone: U-Net channels, skips and output shape; bilinear images / nearest masks;
raw 0 -> ignore 255, raw 1..7 -> 0..6; confusion-matrix IoU and Dice; best-checkpoint loading.
BatchNorm with batch 8 or 16 is not a likely cause. Differences in BatchNorm statistics between districts
are possible; diagnose.py reports them, but the paper found them small for a pretrained ResNet-50.
The classification part was read and its tests run; it was not otherwise audited.

## Verified here / not verified
Verified on CPU with synthetic data: 23 tests; prepare, train, resume, evaluate (both ways), diagnose
with an old-style checkpoint, two spawned data workers.
Not verified: any real-data score, GPU memory use, speed, CUDA mixed precision and Windows itself.

## Reference point
The paper's U-Net reached 47.84% mIoU on the official Test split with an ImageNet-pretrained ResNet-50
and 512 crops. That is a different split, so it is not a target you can compare directly.
