import torch
from torch import nn

import config
from classification.dataset import class_counts, find_eurosat_root, get_dataloaders
from classification.models import build_classifier
from classification.train import evaluate, train_one_epoch


def test_models_output_shape_and_no_softmax():
    for name in config.CLASSIFIER_NAMES:
        model = build_classifier(name).eval()
        scores = model(torch.randn(4, 3, 64, 64))
        assert scores.shape == (4, 10)
        assert not torch.allclose(scores.sum(dim=1), torch.ones(4))   # raw logits, not probabilities


def test_dataloaders_split_without_leakage(fake_eurosat):
    train_loader, validation_loader, test_loader, classes = get_dataloaders(fake_eurosat, batch_size=16)
    assert classes == config.EUROSAT_CLASSES
    train_idx = set(train_loader.dataset.indices)
    validation_idx = set(validation_loader.dataset.indices)
    test_idx = set(test_loader.dataset.indices)
    assert not (train_idx & validation_idx) and not (train_idx & test_idx) and not (validation_idx & test_idx)
    assert len(train_idx) + len(validation_idx) + len(test_idx) == 120
    images, labels = next(iter(train_loader))
    assert images.shape[1:] == (3, 64, 64) and images.dtype == torch.float32
    assert find_eurosat_root(fake_eurosat) == fake_eurosat
    assert class_counts(fake_eurosat)[1].tolist() == [12] * 10


def test_validation_images_are_not_augmented(fake_eurosat):
    _, validation_loader, _, _ = get_dataloaders(fake_eurosat)
    first = validation_loader.dataset[0][0]
    again = validation_loader.dataset[0][0]
    assert torch.equal(first, again)


def test_training_reduces_loss_on_fixed_data(fake_eurosat):
    torch.manual_seed(0)
    train_loader, validation_loader, _, _ = get_dataloaders(fake_eurosat, batch_size=32)
    model = build_classifier("basic")
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    first_loss, _ = train_one_epoch(model, train_loader, loss_function, optimizer, torch.device("cpu"))
    for _ in range(4):
        last_loss, _ = train_one_epoch(model, train_loader, loss_function, optimizer, torch.device("cpu"))
    assert last_loss < first_loss
    loss, accuracy, predictions, labels = evaluate(model, validation_loader, loss_function, torch.device("cpu"))
    assert len(predictions) == len(labels) == len(validation_loader.dataset) and 0 <= accuracy <= 1
