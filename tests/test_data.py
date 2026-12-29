import numpy as np
import pytest
import torch

from src.data import add_label_noise, get_dataloaders, subsample_indices


def test_noise_fraction_exact():
    y = np.random.default_rng(0).integers(0, 10, 10_000)
    y2 = add_label_noise(y, 0.2, 10, seed=0)
    assert (y2 != y).sum() == 2_000          # chaque label choisi change vraiment

def test_noise_zero_is_identity():
    y = np.arange(100) % 10
    assert np.array_equal(add_label_noise(y, 0.0, 10, seed=0), y)

def test_noise_deterministic():
    y = np.arange(1000) % 10
    assert np.array_equal(add_label_noise(y, 0.2, 10, 0), add_label_noise(y, 0.2, 10, 0))
    assert not np.array_equal(add_label_noise(y, 0.2, 10, 0), add_label_noise(y, 0.2, 10, 1))

def test_noisy_labels_in_range():
    y2 = add_label_noise(np.arange(1000) % 10, 0.5, 10, 0)
    assert y2.min() >= 0 and y2.max() <= 9

def test_subsample_unique_and_sized():
    idx = subsample_indices(50_000, 10_000, seed=0)
    assert len(idx) == 10_000 and len(np.unique(idx)) == 10_000 and idx.max() < 50_000

@pytest.mark.slow   # télécharge CIFAR-10
def test_shuffle_seed_does_not_change_noisy_labels():   # Review Focus 3
    _, ev_a, _ = get_dataloaders(n_train=500, shuffle_seed=0)
    _, ev_b, _ = get_dataloaders(n_train=500, shuffle_seed=1)
    ya = torch.cat([y for _, y in ev_a]); yb = torch.cat([y for _, y in ev_b])
    assert torch.equal(ya, yb)
