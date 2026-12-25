"""Member 1: exploratory data analysis of EuroSAT.   python -m classification.eda"""
import argparse
import json

import torch
from torchvision import datasets
from torchvision.transforms import v2

import config
from classification.dataset import class_counts, compute_mean_std, find_eurosat_root
from utils import ensure_dir
from visualization.plots import plot_class_distribution, show_images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=None)
    arguments = parser.parse_args()
    output_dir = ensure_dir(config.CLS_RESULTS_DIR / "eda")

    class_names, counts = class_counts(arguments.data_dir)
    print(f"{'class':<22}{'images':>8}")
    for name, count in zip(class_names, counts.tolist()):
        print(f"{name:<22}{count:>8}")
    print("total", int(counts.sum()))
    plot_class_distribution(class_names, counts.tolist(), "EuroSAT class distribution", output_dir / "class_distribution.png")

    to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    data = datasets.ImageFolder(find_eurosat_root(arguments.data_dir), transform=to_tensor)
    indices_per_class = {label: [] for label in range(len(class_names))}
    for index, label in enumerate(data.targets):
        indices_per_class[label].append(index)
    sample_indices = []
    for label, indices in indices_per_class.items():      # 3 evenly spaced samples of every class
        sample_indices += [indices[position * (len(indices) - 1) // 2] for position in range(3)]
    show_images([data[i][0] for i in sample_indices], [class_names[data[i][1]] for i in sample_indices],
                columns=6, save_path=output_dir / "samples.png")

    sizes = {tuple(data[i][0].shape) for i in sample_indices}
    mean, std = compute_mean_std(arguments.data_dir)
    print("image shapes seen:", sizes, "| mean", [round(v, 4) for v in mean], "| std", [round(v, 4) for v in std])
    (output_dir / "dataset_stats.json").write_text(json.dumps(
        {"classes": class_names, "counts": counts.tolist(), "channel_mean": mean, "channel_std": std}, indent=2))
    print("EDA saved in", output_dir)


if __name__ == "__main__":
    main()
