"""Small helpers used by several modules (device, seed, parameter count)."""
import random
from pathlib import Path

import numpy as np
import torch

import config


def get_device():
    """GPU when available, otherwise CPU (same pattern as the course)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=config.SEED):
    """Fix every random number generator so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(module):
    return sum(parameter.numel() for parameter in module.parameters())


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)
