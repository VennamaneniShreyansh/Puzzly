import argparse
import json
import random

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from puzzly.data.dataset import apply_squircle_mask
from puzzly.data.permutations import generate_permutation_set
from puzzly.data.transforms import build_gpu_transform
from puzzly.model.model_0 import JigsawResNet18


class Jigsaw(Dataset):
    def __init__(self, root, indices, permutations, mask):
        self.root, self.indices, self.permutations, self.mask = root, indices, permutations, mask
        self.to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image = Image.open(f"{self.root}/{self.indices[i]}.jpg").convert("RGB")
        patches = []
        for row in range(3):
            for col in range(3):
                x = col * 42 + random.randint(2, 8)
                y = row * 42 + random.randint(2, 8)
                patch = image.crop((x, y, x + 32, y + 32))
                patches.append(apply_squircle_mask(patch) if self.mask else patch)
        target = random.randrange(len(self.permutations))
        return torch.stack([self.to_tensor(patches[j]) for j in self.permutations[target]]), target


def normalize(x):
    return (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--mask", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(a.labels) as f:
        labels = json.load(f)
    classes = list(range(100))
    random.Random(42).shuffle(classes)
    holdout = set(classes[:20])
    train_indices = [i for i, y in enumerate(labels) if y not in holdout]
    val_indices = [i for i, y in enumerate(labels) if y in holdout]

    permutations = generate_permutation_set()
    train_loader = DataLoader(Jigsaw(a.images, train_indices, permutations, a.mask), a.batch_size, shuffle=True, num_workers=a.workers)
    val_loader = DataLoader(Jigsaw(a.images, val_indices, permutations, a.mask), a.batch_size, num_workers=a.workers)

    model = JigsawResNet18(len(permutations)).to(device)
    augment = build_gpu_transform().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best = -1.0

    for epoch in range(a.epochs):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x = normalize(augment(x.flatten(0, 1))).view(x.shape)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * y.size(0)
        model.eval()
        correct = 0
        with torch.inference_mode():
            for x, y in val_loader:
                x = x.to(device)
                x = normalize(x.flatten(0, 1)).view(x.shape)
                correct += (model(x).argmax(1).cpu() == y).sum().item()
        accuracy = 100 * correct / len(val_indices)
        print(f"epoch {epoch + 1}/{a.epochs} loss {total / len(train_indices):.4f} val {accuracy:.2f}%", flush=True)
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), a.out)


if __name__ == "__main__":
    main()
