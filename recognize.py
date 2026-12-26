import argparse
import json
import random

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from torchvision.transforms import v2


class Images(Dataset):
    def __init__(self, root, items, transform, norm):
        self.root, self.items, self.transform, self.norm = root, items, transform, norm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        index, label = self.items[i]
        x = self.transform(Image.open(f"{self.root}/{index}.jpg").convert("RGB"))
        if self.norm == "instance":
            x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-5)
        return x, label


def split(labels, fraction, seed):
    classes = list(range(100))
    random.Random(42).shuffle(classes)
    train, val = [], []
    for new_label, old_label in enumerate(classes[:20]):
        indices = [i for i, y in enumerate(labels) if y == old_label]
        random.Random(0).shuffle(indices)
        cut = int(0.8 * len(indices))
        pool = indices[:cut]
        random.Random(seed).shuffle(pool)
        train += [(i, new_label) for i in pool[:max(1, int(fraction * len(pool)))]]
        val += [(i, new_label) for i in indices[cut:]]
    return train, val


def build(checkpoint, device):
    base = resnet18(weights=None)
    encoder = nn.Sequential(*list(base.children())[:-1])
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
        encoder.load_state_dict(state, strict=True)
        print("loaded encoder tensors:", len(state))
    return nn.Sequential(encoder, nn.Flatten(), nn.Linear(512, 20)).to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--fraction", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--norm", choices=["none", "instance"], default="none")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(a.labels) as f:
        train_items, val_items = split(json.load(f), a.fraction, a.seed)
    print("train:", len(train_items), "val:", len(val_items))

    to_tensor = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    train_tf = v2.Compose([v2.RandomCrop(128, padding=12), v2.RandomHorizontalFlip(), *to_tensor])
    val_tf = v2.Compose(to_tensor)
    train_loader = DataLoader(Images(a.images, train_items, train_tf, a.norm), a.batch_size, shuffle=True, num_workers=a.workers)
    val_loader = DataLoader(Images(a.images, val_items, val_tf, a.norm), a.batch_size, num_workers=a.workers)

    model = build(a.checkpoint, device)
    if a.probe:
        model[0].requires_grad_(False)
        optimizer = torch.optim.AdamW(model[2].parameters(), lr=1e-2, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(a.epochs):
        model.train()
        if a.probe:
            model[0].eval()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * y.size(0)
        model.eval()
        correct = 0
        with torch.inference_mode():
            for x, y in val_loader:
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        print(f"epoch {epoch + 1}/{a.epochs} loss {total / len(train_items):.4f} val {100 * correct / len(val_items):.2f}%", flush=True)


if __name__ == "__main__":
    main()
