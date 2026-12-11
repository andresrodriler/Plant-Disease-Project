"""Train and evaluate one crop classifier."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import time

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from data import get_dataloaders, load_config


def summarize_matrix(matrix):
    """Rows are true labels; columns are predictions, in class_names order."""
    m = matrix.to(dtype=torch.float64)
    tp = m.diag()
    support = m.sum(dim=1)
    predicted = m.sum(dim=0)
    recall = tp / support.clamp_min(1)
    f1 = 2 * tp / (support + predicted).clamp_min(1)
    return {
        "macro_f1": f1.mean().item(),
        "recall": recall.tolist(),
        "support": support.to(torch.int64).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def run_epoch(model, loader, loss_fn, device, optimizer=None, num_classes=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    matrix = (torch.zeros((num_classes, num_classes), dtype=torch.long, device=device)
              if num_classes is not None else None)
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
            predictions = scores.detach().argmax(dim=1)
            correct += (predictions == labels).sum().item()
            if matrix is not None:
                pair = labels * num_classes + predictions
                matrix += torch.bincount(pair, minlength=num_classes**2).reshape_as(matrix)
            count += labels.numel()
    if not count:
        raise ValueError("Cannot score an empty dataset split")
    return loss_sum / count, correct / count, (summarize_matrix(matrix.cpu()) if matrix is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crop", nargs="?", default="apple",
                        choices=("apple", "corn", "grape", "tomato"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float, help="Override learning rate for one controlled run")
    parser.add_argument("--experiments-csv", type=Path, default=Path("experiments.csv"))
    parser.add_argument("--run-label", default="baseline")
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    config = load_config(args.crop)
    settings = config["train"]
    epochs = settings["epochs"] if args.epochs is None else args.epochs
    lr = float(settings["lr"]) if args.lr is None else args.lr
    if not 0 < lr < float("inf"):
        parser.error("learning rate must be finite and positive")
    if epochs < 1 or settings["patience"] < 1:
        parser.error("epochs and patience must be positive")

    start = time.monotonic()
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
        loss, accuracy, _ = run_epoch(model, data["test"], eval_loss, device)
        print(f"Test loss: {loss:.4f} | Test accuracy: {accuracy:.2%}", flush=True)
        return

    val_counts = set(data["val"].dataset.labels)
    if val_counts != set(range(len(class_names))):
        missing = [name for i, name in enumerate(class_names) if i not in val_counts]
        raise ValueError(f"Validation split is missing classes: {missing}")
    counts = torch.tensor(data["class_counts"], dtype=torch.float32, device=device)
    if (counts <= 0).any():
        raise ValueError("Every class needs at least one training example")
    class_weights = counts.sum() / (len(class_names) * counts)
    train_loss = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=settings["weight_decay"])
    best_score = None
    best_metrics = None
    best_epoch = None
    best_weights = None
    stale_epochs = 0
    print(f"Training {args.crop} for up to {epochs} epochs at lr={lr}", flush=True)
    for epoch in range(1, epochs + 1):
        loss, _, _ = run_epoch(model, data["train"], train_loss, device, optimizer)
        val_loss, val_accuracy, metrics = run_epoch(
            model, data["val"], eval_loss, device, num_classes=len(class_names))
        macro_f1 = metrics["macro_f1"]
        print(f"Epoch {epoch}/{epochs} | Train loss: {loss:.4f} | "
              f"Validation loss: {val_loss:.4f} | Validation accuracy: {val_accuracy:.2%} | "
              f"Validation macro-F1: {macro_f1:.2%}",
              flush=True)
        # Macro-F1 is the primary objective. Loss breaks exact ties.
        score = (macro_f1, -val_loss)
        if best_score is None or score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = {**metrics, "accuracy": val_accuracy, "loss": val_loss}
            best_weights = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= settings["patience"]:
                print("Early stopping: validation macro-F1/loss score stopped improving.", flush=True)
                break

    if best_weights is None:
        raise RuntimeError("Training produced no valid checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, weights_path)
    classes_path.write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")
    report_path = args.output_dir / f"{args.crop}_validation.json"
    report = {"crop": args.crop, "class_names": class_names, "best_epoch": best_epoch,
              "run_label": args.run_label, "learning_rate": lr, **best_metrics}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    row = {"crop": args.crop, "run_label": args.run_label, "seed": config["data"]["seed"],
           "learning_rate": lr, "epoch_budget": epochs, "epochs_run": epoch,
           "best_epoch": best_epoch, "validation_samples": sum(report["support"]),
           "macro_f1": f'{report["macro_f1"]:.8f}', "accuracy": f'{report["accuracy"]:.8f}',
           "validation_loss": f'{report["loss"]:.8f}',
           "seconds": round(time.monotonic() - start, 1), "report": str(report_path)}
    args.experiments_csv.parent.mkdir(parents=True, exist_ok=True)
    if args.experiments_csv.exists() and args.experiments_csv.stat().st_size:
        with args.experiments_csv.open(newline="", encoding="utf-8") as stream:
            if next(csv.reader(stream)) != list(row):
                raise ValueError(f"Unexpected columns in {args.experiments_csv}; choose a new path.")
    with args.experiments_csv.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(f"Saved {weights_path} and {classes_path} | Best validation macro-F1: "
          f'{report["macro_f1"]:.2%} (epoch {best_epoch})', flush=True)
    for name, recall, support in zip(class_names, report["recall"], report["support"]):
        print(f"  {name}: recall {recall:.2%} ({support} validation images)")
    print(f'Saved validation confusion matrix to {report_path}', flush=True)


if __name__ == "__main__":
    main()
