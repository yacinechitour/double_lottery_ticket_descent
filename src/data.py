"""CIFAR-10 subset with label noise.

`data_seed` picks the training images and the wrong labels.
`shuffle_seed` only changes the order of the training batches.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10

NUM_CLASSES = 10
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def subsample_indices(n_total: int, n: int, seed: int) -> np.ndarray:
    """Pick n different indices between 0 and n_total - 1."""
    rng = np.random.default_rng(seed)
    return rng.choice(n_total, size=n, replace=False)


def add_label_noise(labels: np.ndarray, noise: float, num_classes: int, seed: int) -> np.ndarray:
    """Return a copy of labels where a fraction `noise` is replaced by another class."""
    rng = np.random.default_rng(seed)
    n_noisy = round(noise * len(labels))
    idx = rng.choice(len(labels), size=n_noisy, replace=False)

    # Adding 1 to 9 modulo 10 always gives a different class, each with the same probability.
    shift = rng.integers(1, num_classes, size=n_noisy)
    noisy = labels.copy()
    noisy[idx] = (labels[idx] + shift) % num_classes
    return noisy


def _to_dataset(images: np.ndarray, labels: np.ndarray) -> TensorDataset:
    """Turn uint8 images (N, 32, 32, 3) into normalized float tensors (N, 3, 32, 32)."""
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    return TensorDataset(x, torch.from_numpy(labels).long())


def get_dataloaders(
    n_train: int = 10_000,
    noise: float = 0.2,
    data_seed: int = 0,
    shuffle_seed: int = 0,
    batch_size: int = 128,
    root: str = "data",
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, train_eval_loader, test_loader).

    Both train loaders hold the same images and noisy labels; only the first one shuffles.
    The test set is complete and its labels are clean.
    """
    train = CIFAR10(root, train=True, download=True)
    test = CIFAR10(root, train=False, download=True)

    idx = subsample_indices(len(train), n_train, data_seed)
    noisy_labels = add_label_noise(np.array(train.targets)[idx], noise, NUM_CLASSES, data_seed)
    train_set = _to_dataset(train.data[idx], noisy_labels)
    test_set = _to_dataset(test.data, np.array(test.targets))

    generator = torch.Generator().manual_seed(shuffle_seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    train_eval_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, train_eval_loader, test_loader
