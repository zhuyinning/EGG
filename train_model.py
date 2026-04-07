# Modified train_model.py using ResNet50 with partial freezing

import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

import config

IMAGE_ROOT = config.IMAGE_DATA_PATH
LABEL_XLSX_NAME = "subjects_information_EEG_128channels_resting_lanzhou_2015.xlsx"
LABEL_XLSX_PATH = os.path.join(config.RAW_DATA_PATH, LABEL_XLSX_NAME)

if not os.path.exists(LABEL_XLSX_PATH):
    LABEL_XLSX_PATH = "./subjects.xlsx"

SAVE_MODEL = "./best_model_128ch.pth"

# Load label dict
def load_labels():
    df = pd.read_excel(LABEL_XLSX_PATH)
    label_map = {"HC": 0, "MDD": 1}
    label_dict = {}

    for _, row in df.iterrows():
        sid_raw = row["subject id"]
        sid_str = str(sid_raw).strip()
        if len(sid_str) == 7:
            sid = "0" + sid_str
        else:
            sid = sid_str
        if "type" in row and isinstance(row["type"], str):
            label_str = row["type"].strip()
            if label_str in label_map:
                label_dict[sid] = label_map[label_str]

    print(f"Loaded {len(label_dict)} subject labels.")
    return label_dict

# Dataset
class EEGImageDataset(Dataset):
    def __init__(self, subject_list, label_dict, transform=None):
        self.samples = []
        self.transform = transform

        for sid in subject_list:
            folder = os.path.join(IMAGE_ROOT, sid)
            if not os.path.exists(folder):
                continue
            label = label_dict[sid]
            for img in os.listdir(folder):
                if img.endswith(".png"):
                    self.samples.append((os.path.join(folder, img), label))

        print(f"Loaded {len(self.samples)} images from {len(subject_list)} subjects.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
        
# Training functions
def train_one_epoch(model, loader, optimizer, device, criterion):
    model.train()
    total, correct, loss_sum = 0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        _, pred = outputs.max(1)
        correct += pred.eq(labels).sum().item()
        total += labels.size(0)

    return correct / total, loss_sum / len(loader)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, pred = outputs.max(1)
        correct += pred.eq(labels).sum().item()
        total += labels.size(0)
    return correct / total

# Main
def main():
    label_dict = load_labels()

    subjects = sorted(os.listdir(IMAGE_ROOT))
    subjects = [s for s in subjects if s in label_dict]
    random.shuffle(subjects)

    N = len(subjects)
    train_sub = subjects[: int(0.7 * N)]
    val_sub   = subjects[int(0.7 * N): int(0.85 * N)]
    test_sub  = subjects[int(0.85 * N):]

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_ds = EEGImageDataset(train_sub, label_dict, transform)
    val_ds   = EEGImageDataset(val_sub, label_dict, transform)
    test_ds  = EEGImageDataset(test_sub, label_dict, transform)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=16, shuffle=False)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)

    # NEW MODEL: ResNet50 + partial freeze
    print("Using transfer learning: ResNet50 (freeze layer1–3, train layer4+fc)")

    model = models.resnet50(weights="IMAGENET1K_V1")

    for name, param in model.named_parameters():
        if not name.startswith("layer4") and not name.startswith("fc"):
            param.requires_grad = False

    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
    nn.Dropout(0.5),       # dropout can be changed to：0.3–0.6
    nn.Linear(num_ftrs, 2)
)
    model = model.to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-4,
    )

    criterion = nn.CrossEntropyLoss()
    best_val = 0

    for epoch in range(10):
        train_acc, train_loss = train_one_epoch(model, train_loader, optimizer, device, criterion)
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}: Train={train_acc:.3f}, Val={val_acc:.3f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), SAVE_MODEL)
            print("  >> Saved best model")

    print("\n==== Final Test ====")
    model.load_state_dict(torch.load(SAVE_MODEL))
    test_acc = evaluate(model, test_loader, device)
    print("Test Accuracy:", test_acc)

if __name__ == "__main__":
    main()
