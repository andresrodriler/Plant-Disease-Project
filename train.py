"""Train and evaluate one crop classifier."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from data import get_dataloaders, load_config


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for batch, (images, labels) in enumerate(loader, 1):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            scores = model(images)
            losses = loss_fn(scores, labels)
            if training:
                losses.mean().backward()
                optimizer.step()
                if batch % 10 == 0:
                    print(f"  Training batch {batch}/{len(loader)}", flush=True)
            loss_sum += losses.detach().sum().item()
            correct += (scores.argmax(dim=1) == labels).sum().item()
            count += labels.numel()
    return loss_sum / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", nargs="?", default="apple",
                        choices=("apple", "corn", "grape", "tomato"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    config = load_config(args.crop)
    settings = config["train"]
    epochs = settings["epochs"] if args.epochs is None else args.epochs
    if epochs < 1 or settings["patience"] < 1:
        parser.error("epochs and patience must be positive")

    torch.manual_seed(config["data"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.crop} data on {device}...", flush=True)
    data = get_dataloaders(args.crop)
    class_names = data["class_names"]
    model = resnet18(weights=None if args.test_only else ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.to(device)

    weights_path = args.output_dir / f"{args.crop}.pth"
    classes_path = args.output_dir / f"{args.crop}_classes.json"
    eval_loss = nn.CrossEntropyLoss(reduction="none")
    if args.test_only:
        if json.loads(classes_path.read_text(encoding="utf-8")) != class_names:
            raise ValueError("Saved class order differs from the loader's class order")
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        loss, accuracy = run_epoch(model, data["test"], eval_loss, device)
        print(f"Test loss: {loss:.4f} | Test accuracy: {accuracy:.2%}", flush=True)
        return

    counts = torch.tensor(data["class_counts"], dtype=torch.float32, device=device)
    if (counts <= 0).any():
        raise ValueError("Every class needs at least one training example")
    class_weights = counts.sum() / (len(class_names) * counts)
    train_loss = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"],
                                 weight_decay=settings["weight_decay"])
    best_loss = float("inf")
    best_weights = None
    stale_epochs = 0
    print(f"Training {args.crop} for up to {epochs} epochs at lr={settings['lr']}", flush=True)
    for epoch in range(1, epochs + 1):
        loss, _ = run_epoch(model, data["train"], train_loss, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, data["val"], eval_loss, device)
        print(f"Epoch {epoch}/{epochs} | Train loss: {loss:.4f} | "
              f"Validation loss: {val_loss:.4f} | Validation accuracy: {val_accuracy:.2%}",
              flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= settings["patience"]:
                print("Early stopping: validation loss stopped improving.", flush=True)
                break

    if best_weights is None:
        raise RuntimeError("Training produced no valid checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, weights_path)
    classes_path.write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {weights_path} and {classes_path} | Best validation loss: {best_loss:.4f}",
          flush=True)


if __name__ == "__main__":
    main()
