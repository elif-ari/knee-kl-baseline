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

# LR (önceki iyi öğrenen ayar)
BACKBONE_LR = 1e-4
HEAD_LR = 3e-4
WEIGHT_DECAY = 1e-4

GRAD_CLIP_NORM = 1.0
PATIENCE = 3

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
print("Train/Val:", len(train_df), len(val_df))

train_counts = train_df["label"].value_counts().sort_index()
val_counts   = val_df["label"].value_counts().sort_index()
print("Train class counts:", train_counts.to_dict())
print("Val class counts:",   val_counts.to_dict())

# -----------------------
# TRANSFORMS (CRITICAL: NORMALIZE)
# -----------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

train_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.90, 1.0)),
    transforms.RandomRotation(7),
    transforms.RandomHorizontalFlip(0.30),
    transforms.ColorJitter(brightness=0.06, contrast=0.06),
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
    def __init__(self, df, transform=None, base_dir: Path | None = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = Path(row["path"])
        label = int(row["label"])

        if not img_path.is_absolute() and self.base_dir is not None:
            img_path = self.base_dir / img_path

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)

train_ds = KneeDataset(train_df, transform=train_tf, base_dir=BASE_DIR)
val_ds   = KneeDataset(val_df,   transform=eval_tf,  base_dir=BASE_DIR)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -----------------------
# MODEL (ORDINAL)
# -----------------------
class OrdinalNet(nn.Module):
    """
    Backbone + ordinal head -> 4 logits (NUM_CLASSES-1)
    """
    def __init__(self, backbone_name="tf_efficientnet_b0", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        self.head = nn.Linear(feat_dim, NUM_CLASSES - 1)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)

model = OrdinalNet(pretrained=True).to(device)

# -----------------------
# ORDINAL HELPERS
# -----------------------
def labels_to_ordinal_targets(labels: torch.Tensor) -> torch.Tensor:
    thresholds = torch.arange(NUM_CLASSES - 1, device=labels.device)
    return (labels.unsqueeze(1) > thresholds).float()

def probs_to_class(probs: torch.Tensor, thresholds=(0.5, 0.5, 0.5, 0.5)) -> torch.Tensor:
    thr = torch.tensor(thresholds, device=probs.device).view(1, -1)
    return (probs > thr).sum(dim=1)

# -----------------------
# LOSS (CLASS-WEIGHTED ORDINAL BCE)  ✅ CRITICAL FIX
# -----------------------
counts = train_counts.values.astype(np.float32)  # [c0,c1,c2,c3,c4]
inv = 1.0 / counts
inv = inv / inv.sum()  # normalize

# threshold k: positive = y > k
pos_w = np.array([
    inv[1] + inv[2] + inv[3] + inv[4],  # P(y>0)
    inv[2] + inv[3] + inv[4],           # P(y>1)
    inv[3] + inv[4],                    # P(y>2)
    inv[4],                             # P(y>3)
], dtype=np.float32)

pos_weight = torch.tensor(pos_w, device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

print("✅ Using pos_weight for ordinal thresholds:", pos_w.tolist())

# -----------------------
# OPTIM / SCHED
# -----------------------
optimizer = torch.optim.AdamW(
    [
        {"params": model.backbone.parameters(), "lr": BACKBONE_LR},
        {"params": model.head.parameters(), "lr": HEAD_LR},
    ],
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=1
)

acc_metric = MulticlassAccuracy(num_classes=NUM_CLASSES).to(device)
f1_metric  = MulticlassF1Score(num_classes=NUM_CLASSES, average="macro").to(device)

def run_one_epoch(loader, train=True, thresholds=(0.5,0.5,0.5,0.5)):
    model.train() if train else model.eval()
    total_loss = 0.0
    acc_metric.reset()
    f1_metric.reset()

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        targets = labels_to_ordinal_targets(labels)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        probs = torch.sigmoid(logits)
        preds = probs_to_class(probs, thresholds=thresholds)

        acc_metric.update(preds, labels)
        f1_metric.update(preds, labels)

    avg_loss = total_loss / len(loader.dataset)
    acc = acc_metric.compute().item()
    f1  = f1_metric.compute().item()
    return avg_loss, acc, f1

# -----------------------
# TRAIN LOOP + EARLY STOP
# -----------------------
best_val_f1 = -1.0
bad_epochs = 0
best_path = RUNS_DIR / "best_ordinal.pt"

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc, tr_f1 = run_one_epoch(train_loader, train=True)
    va_loss, va_acc, va_f1 = run_one_epoch(val_loader,   train=False)

    lr_backbone = optimizer.param_groups[0]["lr"]
    lr_head     = optimizer.param_groups[1]["lr"]

    print(
        f"Epoch {epoch:02d} | "
        f"train loss {tr_loss:.4f} acc {tr_acc:.4f} f1 {tr_f1:.4f} | "
        f"val loss {va_loss:.4f} acc {va_acc:.4f} f1 {va_f1:.4f} | "
        f"lr_backbone {lr_backbone:.6f} lr_head {lr_head:.6f}"
    )

    scheduler.step(va_f1)

    if va_f1 > best_val_f1:
        best_val_f1 = va_f1
        bad_epochs = 0
        torch.save(model.state_dict(), best_path)
        print("  ✅ best saved:", best_path.name, "val_f1=", round(best_val_f1, 4))
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"🛑 Early stopping (no val_f1 improvement for {PATIENCE} epochs)")
            break

print("Best val_f1:", round(best_val_f1, 4))
print("✅ best checkpoint:", best_path)