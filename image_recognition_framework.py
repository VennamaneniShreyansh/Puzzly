"""
Image-recognition starter framework for the two supplied checkpoints.

Expected dataset layout:
data/
    train/
        class_a/
        class_b/
    val/
        class_a/
        class_b/

The checkpoints contain a ResNet-18-style feature encoder and a 50-class head.
The framework preserves the encoder and the first classifier layer, then
replaces only the final classification layer when the dataset class count differs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm.auto import tqdm


IMAGE_SIZE = 96
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 1e-4

# These are provisional preprocessing values. Match the original training
# notebook's normalization and augmentation once that notebook is available.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ImageRecognitionModel(nn.Module):
    """Architecture inferred from the supplied state_dict checkpoints."""

    def __init__(self, num_classes: int):
        super().__init__()

        resnet = models.resnet18(weights=None)

        # The checkpoint keys encoder.0 ... encoder.7 correspond to the
        # ResNet-18 stem and four residual stages, without avgpool/fc.
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])

        # Checkpoint shapes: 512 x 3 x 3 -> 512 -> 50 classes.
        # 96x96 inputs produce a 3x3 final feature map in this architecture.
        self.classifier = nn.Sequential(
            nn.Linear(512 * 3 * 3, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        features = torch.flatten(features, start_dim=1)
        return self.classifier(features)


def load_checkpoint(
    model: ImageRecognitionModel,
    checkpoint_path: str | Path,
    device: torch.device,
) -> ImageRecognitionModel:
    """Load the compatible learned weights, adapting the final layer if needed."""
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Keep the encoder and hidden classifier layer. The final layer is copied
    # only when its output size matches the requested dataset class count.
    compatible_state = {
        key: value
        for key, value in state.items()
        if key in model.state_dict()
        and model.state_dict()[key].shape == value.shape
    }

    result = model.load_state_dict(compatible_state, strict=False)

    print(f"\nLoaded checkpoint: {checkpoint_path}")
    print(f"Loaded tensors: {len(compatible_state)} / {len(model.state_dict())}")
    if result.missing_keys:
        print("New/unloaded layers:", result.missing_keys)
    if result.unexpected_keys:
        print("Unused checkpoint keys:", result.unexpected_keys)

    return model



def make_loaders(data_dir: str, batch_size: int, workers: int):
    """Create high-throughput CIFAR-100 loaders for a local machine or Colab."""

    stats = (
        (0.5071, 0.4867, 0.4408),
        (0.2675, 0.2565, 0.2761)
    )

    train_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*stats)
    ])

    test_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(*stats)
    ])

    train_dataset = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform
    )

    # pin_memory enables faster host-to-GPU copies. persistent_workers avoids
    # restarting worker processes each epoch (but requires workers > 0).
    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_options,
    )

    val_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options,
    )

    return train_loader, val_loader, train_dataset.classes


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool = False,
):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


def train(model, train_loader, val_loader, device, epochs=EPOCHS, amp=False):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        seen = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        val_loss, val_accuracy = evaluate(model, val_loader, device, amp)
        train_loss = running_loss / max(seen, 1)

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train loss {train_loss:.4f} | "
            f"val loss {val_loss:.4f} | "
            f"val accuracy {val_accuracy:.2f}%"
        )

    return model


def run_one(
    name, checkpoint, train_loader, val_loader, num_classes, device, epochs, amp, compile_model
):
    model = ImageRecognitionModel(num_classes=num_classes).to(device)
    if checkpoint is not None:
        model = load_checkpoint(model, checkpoint, device)
    if compile_model:
        if not hasattr(torch, "compile"):
            raise RuntimeError("--compile requires PyTorch 2.0 or newer.")
        model = torch.compile(model)
    model = train(model, train_loader, val_loader, device, epochs, amp)

    val_loss, val_accuracy = evaluate(model, val_loader, device, amp)
    output_path = Path(f"{name}_adapted.pth")
    # torch.compile wraps the module and prefixes saved state-dict keys.
    # Save the original module so the file can be loaded with this script
    # regardless of whether --compile was used for training.
    model_to_save = model._orig_mod if compile_model else model
    torch.save(model_to_save.state_dict(), output_path)
    print(f"{name}: final validation accuracy = {val_accuracy:.2f}%")
    print(f"Saved adapted weights to {output_path.resolve()}")
    return val_accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="./data", help="CIFAR-100 download/cache folder")
    parser.add_argument("--model", choices=["nomask", "masked", "scratch", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--workers", type=int, default=min(4, os.cpu_count() or 1),
        help="DataLoader workers; Colab usually performs well with 2-4.",
    )
    parser.add_argument(
        "--compile", action="store_true",
        help="Use torch.compile when supported (first epoch will be slower).",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    print(f"Device: {device} | AMP: {amp} | workers: {args.workers}")

    train_loader, val_loader, classes = make_loaders(args.data, args.batch_size, args.workers)
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")

    checkpoints = {
        "nomask": "best_model_nomask (1).pth",
        "masked": "best_model_masked (1).pth",
        "scratch": None,
    }
    selected = list(checkpoints) if args.model == "all" else [args.model]

    results = {}
    for name in selected:
        checkpoint = checkpoints[name]
        if checkpoint is not None and not Path(checkpoint).is_file():
            raise FileNotFoundError(
                f"Could not find {checkpoint}. Put the checkpoint beside this script "
                "or update the path in the checkpoints dictionary."
            )
        torch.manual_seed(42)
        model_results = run_one(
            name, checkpoint, train_loader, val_loader,
            num_classes, device, args.epochs, amp, args.compile
        )
        results[name] = model_results

    print("\nValidation comparison")
    for name, accuracy in results.items():
        print(f"{name:>8}: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
