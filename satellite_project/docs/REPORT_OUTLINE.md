# Final report outline
1. Introduction: problem, why classification and segmentation, objectives
2. Background from the course: tensors, Dataset/DataLoader, CNN layers, training loop, overfitting (map to notebooks)
3. Datasets: EuroSAT (source, classes, counts, sample figure), LoveDA (annotation format, classes, ignore value, splits, licence, preprocessing, pairing check)
4. Data pipelines: transforms, augmentation, split strategy and leakage discussion, mask handling rules
5. Classification: Model A and B architectures (layer table, parameters), training settings, curves, test accuracy, per-class accuracy, confusion matrices, report, comparison, error analysis (most confused pairs, wrong examples)
6. Segmentation: U-Net (encoder, decoder, skip connections, output), loss and class weights, training settings, curves, pixel accuracy, per-class IoU, mean IoU, Dice, example masks, error analysis
7. Application: architecture, pages, how it loads the weights, screenshots
8. Testing: unit/integration tests, what they cover and what they do not
9. Limitations and honest discussion (resolution 256, no pretrained models, validation leakage caveat, domain shift Urban/Rural, EuroSAT tiles vs large uploads)
10. Additions beyond the course (table from COURSE_MAPPING.md)
11. Team contributions (TEAM_ROLES.md), conclusion and future work
Appendix: commands to reproduce, hardware, seeds. **All numbers come from `results/`.**
