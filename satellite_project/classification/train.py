"""Member 3: train a classifier.   python -m classification.train --model basic --epochs 20

Same loop structure as the course: train_one_epoch / evaluate, model.train() / model.eval(),
torch.no_grad() for evaluation, CrossEntropyLoss, Adam, state_dict saving. The weights with
the best validation accuracy are kept (the 'early stopping' idea of the course, without Keras).
The test set is NOT used here; evaluation/evaluate_classification.py uses it once at the end."""
import argparse
import json

import torch
from torch import nn

import config
from classification.dataset import get_dataloaders
from classification.models import build_classifier
from utils import count_parameters, ensure_dir, get_device, set_seed


def train_one_epoch(model, data_loader, loss_function, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch_images, batch_labels in data_loader:
        batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
        scores = model(batch_images)
        loss = loss_function(scores, batch_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (scores.argmax(dim=1) == batch_labels).sum().item()
        total += len(batch_labels)
    return total_loss / len(data_loader), correct / total


def evaluate(model, data_loader, loss_function, device):
    """Returns loss, accuracy, all predictions and all labels."""
    model.eval()
    total_loss, all_predictions, all_labels = 0.0, [], []
    with torch.no_grad():
        for batch_images, batch_labels in data_loader:
            batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
            scores = model(batch_images)
            total_loss += loss_function(scores, batch_labels).item()
            all_predictions.append(scores.argmax(dim=1).cpu())
            all_labels.append(batch_labels.cpu())
    predictions, labels = torch.cat(all_predictions), torch.cat(all_labels)
    return total_loss / len(data_loader), (predictions == labels).float().mean().item(), predictions, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=config.CLASSIFIER_NAMES, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=None,
                        help="default: 0 for basic, 1e-4 for improved")
    parser.add_argument("--batch_size", type=int, default=config.CLS_BATCH_SIZE)
    parser.add_argument("--data_dir", default=None)
    arguments = parser.parse_args()

    set_seed()
    device = get_device()
    weight_decay = arguments.weight_decay
    if weight_decay is None:
        weight_decay = 1e-4 if arguments.model == "improved" else 0.0

    train_loader, validation_loader, _, class_names = get_dataloaders(arguments.data_dir, arguments.batch_size)
    assert class_names == config.EUROSAT_CLASSES, f"Unexpected classes: {class_names}"

    model = build_classifier(arguments.model).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=arguments.lr, weight_decay=weight_decay)
    print(f"device {device} | model {arguments.model} | parameters {count_parameters(model):,} | weight_decay {weight_decay}")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_validation_accuracy = 0.0
    ensure_dir(config.WEIGHTS_DIR)
    ensure_dir(config.CLS_RESULTS_DIR)
    for epoch in range(arguments.epochs):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, loss_function, optimizer, device)
        validation_loss, validation_accuracy, _, _ = evaluate(model, validation_loader, loss_function, device)
        for key, value in zip(history, (train_loss, validation_loss, train_accuracy, validation_accuracy)):
            history[key].append(value)
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(model.state_dict(), config.CLASSIFIER_WEIGHTS[arguments.model])
        print(f"Epoch {epoch + 1}/{arguments.epochs} | train loss {train_loss:.4f} acc {train_accuracy:.2%} | "
              f"val loss {validation_loss:.4f} acc {validation_accuracy:.2%}")

    history_path = config.CLS_RESULTS_DIR / f"history_{arguments.model}.json"
    history_path.write_text(json.dumps(history, indent=2))
    print(f"Best validation accuracy {best_validation_accuracy:.2%}. Weights: {config.CLASSIFIER_WEIGHTS[arguments.model]}")


if __name__ == "__main__":
    main()
