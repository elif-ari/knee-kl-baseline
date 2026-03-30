from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from torchmetrics.classification import MulticlassF1Score, MulticlassAccuracy

# -----------------------
# SETTINGS
# -----------------------
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 20
NUM_CLASSES = 5
SEED = 42

LR = 1e-4
WEIGHT_DECAY = 1e-4

torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df   = pd.read_csv(DATA_DIR / "val.csv")

# -----------------------
# TRANSFORMS
# -----------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

train_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# -----------------------
# DATASET
# -----------------------
class KneeDataset(Dataset):
    def __init__(self, df, transform=None, base_dir=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = Path(row["path"])
        label = int(row["label"])

        if not img_path.is_absolute():
            img_path = self.base_dir / img_path

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label)

train_ds = KneeDataset(train_df, train_tf, BASE_DIR)
val_ds   = KneeDataset(val_df, eval_tf, BASE_DIR)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE)

# -----------------------
# MODEL
# -----------------------
model = timm.create_model("tf_efficientnet_b0", pretrained=True, num_classes=NUM_CLASSES)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

acc_metric = MulticlassAccuracy(num_classes=NUM_CLASSES).to(device)
f1_metric  = MulticlassF1Score(num_classes=NUM_CLASSES, average="macro").to(device)

# -----------------------
# TRAIN LOOP
# -----------------------
best_f1 = -1
save_path = RUNS_DIR / "best_efficientnet.pt"

for epoch in range(EPOCHS):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        logits = model(imgs)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # validation
    model.eval()
    acc_metric.reset()
    f1_metric.reset()

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            preds = torch.argmax(logits, dim=1)

            acc_metric.update(preds, labels)
            f1_metric.update(preds, labels)

    acc = acc_metric.compute().item()
    f1  = f1_metric.compute().item()

    print(f"Epoch {epoch+1} | acc {acc:.4f} f1 {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), save_path)
        print("✅ best saved")

print("Best F1:", best_f1)