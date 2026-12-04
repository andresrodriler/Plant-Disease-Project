"""Train ResNet18 for one epoch on apple leaves and report validation metrics."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from data import get_dataloaders


def main():
    data = get_dataloaders("apple")
    print("Classes:", data["class_names"], flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(data["class_names"]))
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    train_loss = 0.0
    train_count = 0
    print(f"Training on {device}...", flush=True)
    for batch_number, (images, labels) in enumerate(data["train"], start=1):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)
        train_count += labels.size(0)
        if batch_number % 10 == 0:
            print(f"Trained on {batch_number} batches", flush=True)

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_count = 0
    with torch.no_grad():
        for images, labels in data["val"]:
            images, labels = images.to(device), labels.to(device)
            scores = model(images)
            val_loss += loss_fn(scores, labels).item() * labels.size(0)
            val_correct += (scores.argmax(dim=1) == labels).sum().item()
            val_count += labels.size(0)

    print(f"Training loss: {train_loss / train_count:.4f}")
    print(f"Validation loss: {val_loss / val_count:.4f}")
    print(f"Validation accuracy: {val_correct / val_count:.1%}")


if __name__ == "__main__":
    main()
