"""
Adım 1 — Label Smoothing
Seed 52 ile çalışır (en iyi val F1'i veren seed).
Baseline ile karşılaştırma için runs/seed_52_ls/ klasörüne kaydeder.

Çalıştırma:
    python 07_train_label_smoothing.py
"""

from pathlib import Path
import random
import warnings
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings('ignore')

# -----------------------
# Ayarlar
# -----------------------
IMG_SIZE            = 224
BATCH_SIZE          = 32
NUM_CLASSES         = 5
NUM_ORDINAL_OUTPUTS = NUM_CLASSES - 1
SEED                = 52          # en iyi seed

EPOCHS        = 25
FREEZE_EPOCHS = 3

BACKBONE_NAME = 'tf_efficientnet_b3'

HEAD_LR       = 3e-4
BACKBONE_LR   = 3e-5
WEIGHT_DECAY  = 1e-4

ALPHA         = 0.5
FOCAL_GAMMA   = 2.0
PATIENCE      = 7

# -----------------------------------------------
# LABEL SMOOTHING ayarları
# -----------------------------------------------
LS_EPSILON    = 0.1   # CE tarafı için smoothing (0.05–0.15 arası dene)
ORD_SMOOTH    = 0.05  # Ordinal BCE tarafı için smoothing
#   ordinal hedef: [0,0,1,1] → [0.05, 0.05, 0.95, 0.95]
#   yani 0 → ORD_SMOOTH, 1 → 1 - ORD_SMOOTH
# -----------------------------------------------

THRESHOLD_GRID = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

# -----------------------
# Seed
# -----------------------
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

seed_everything(SEED)

# -----------------------
# Yollar
# -----------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
RUNS_DIR = BASE_DIR / 'runs' / f'seed_{SEED}_ls'   # ayrı klasör
RUNS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)
print(f'\n{"="*55}')
print(f'  SEED={SEED} | LS_EPSILON={LS_EPSILON} | ORD_SMOOTH={ORD_SMOOTH}')
print(f'{"="*55}\n')

# -----------------------
# CSV yükle
# -----------------------
train_df = pd.read_csv(DATA_DIR / 'train.csv')
val_df   = pd.read_csv(DATA_DIR / 'val.csv')
test_df  = pd.read_csv(DATA_DIR / 'test.csv')

print('Train:', len(train_df))
print('Val  :', len(val_df))
print('Test :', len(test_df))

counts = train_df['label'].value_counts().sort_index().values
print('Train class counts:', counts)

# -----------------------
# Normalize
# -----------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# -----------------------
# Augmentations (seed sweep ile aynı)
# -----------------------
train_tf = A.Compose([
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.7),
    A.RandomResizedCrop(
        size=(IMG_SIZE, IMG_SIZE),
        scale=(0.80, 1.0),
        ratio=(0.90, 1.10),
        p=1.0,
    ),
    A.HorizontalFlip(p=0.3),
    A.Rotate(limit=12, border_mode=cv2.BORDER_CONSTANT, p=0.5),
    A.ElasticTransform(alpha=80, sigma=8, p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.3),
    A.GaussNoise(var_limit=(5.0, 25.0), p=0.3),
    A.CoarseDropout(
        max_holes=4,
        max_height=IMG_SIZE // 10,
        max_width=IMG_SIZE // 10,
        fill_value=0,
        p=0.3,
    ),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

eval_tf = A.Compose([
    A.Resize(256, 256),
    A.CenterCrop(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

# -----------------------
# Dataset
# -----------------------
class KneeDataset(Dataset):
    def __init__(self, df, transform=None, base_dir: Path = None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform
        self.base_dir  = base_dir

    def __len__(self):
        return len(self.df)

    @staticmethod
    def label_to_ordinal(label: int, smooth: float = ORD_SMOOTH):
        """
        Smoothed ordinal encoding:
            0  →  smooth        (kesin 0 yerine biraz pozitif)
            1  →  1 - smooth    (kesin 1 yerine biraz negatif)
        """
        ordinal = np.full(NUM_ORDINAL_OUTPUTS, smooth, dtype=np.float32)
        ordinal[:label] = 1.0 - smooth
        return ordinal

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = Path(row['path'])
        label    = int(row['label'])

        if not img_path.is_absolute() and self.base_dir is not None:
            img_path = self.base_dir / img_path

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'Okunamayan görüntü: {img_path}')
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.transform:
            img = self.transform(image=img)['image']

        ordinal_label = self.label_to_ordinal(label)

        return (
            img,
            torch.tensor(ordinal_label, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
            str(img_path),
        )

# -----------------------
# WeightedRandomSampler
# -----------------------
class_weights_np = 1.0 / counts.astype(np.float32)
sample_weights   = class_weights_np[train_df['label'].values]
sample_weights_t = torch.DoubleTensor(sample_weights)

sampler = WeightedRandomSampler(
    weights=sample_weights_t,
    num_samples=len(sample_weights_t),
    replacement=True,
)

# -----------------------
# DataLoader
# -----------------------
train_ds = KneeDataset(train_df, transform=train_tf, base_dir=BASE_DIR)
val_ds   = KneeDataset(val_df,   transform=eval_tf,  base_dir=BASE_DIR)
test_ds  = KneeDataset(test_df,  transform=eval_tf,  base_dir=BASE_DIR)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, sampler=sampler,
    num_workers=0, drop_last=False,
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
)

# -----------------------
# Model
# -----------------------
class OrdinalNet(nn.Module):
    def __init__(self, backbone_name=BACKBONE_NAME, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0
        )
        feat_dim      = self.backbone.num_features
        self.head_ord = nn.Linear(feat_dim, NUM_ORDINAL_OUTPUTS)
        self.head_ce  = nn.Linear(feat_dim, NUM_CLASSES)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head_ord(feats), self.head_ce(feats)

model = OrdinalNet(pretrained=True).to(device)

# -----------------------
# Backbone freeze/unfreeze
# -----------------------
def set_backbone_trainable(m, trainable):
    for p in m.backbone.parameters():
        p.requires_grad = trainable

# -----------------------
# Focal Loss  +  Label Smoothing (CE tarafı)
# -----------------------
class FocalLossWithSmoothing(nn.Module):
    """
    Focal loss + label smoothing.
    label_smoothing: PyTorch cross_entropy'nin built-in parametresi (≥1.10).
    """
    def __init__(self, gamma: float = 2.0, weight=None, label_smoothing: float = 0.1):
        super().__init__()
        self.gamma          = gamma
        self.weight         = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction='none',
        )
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

# -----------------------
# Hybrid Loss  (ordinal smooth BCE  +  focal+LS CE)
# -----------------------
class HybridLossLS(nn.Module):
    """
    Ordinal tarafı: smoothed hedeflerle BCEWithLogitsLoss
                    (hedefler Dataset'te zaten smoothed geliyor)
    CE tarafı:      FocalLoss + label_smoothing
    """
    def __init__(self, ce_weight, alpha=0.5, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.bce   = nn.BCEWithLogitsLoss()   # hedef zaten smoothed
        self.focal = FocalLossWithSmoothing(
            gamma=gamma, weight=ce_weight, label_smoothing=label_smoothing
        )

    def forward(self, logits_ord, logits_ce, ord_targets, ce_targets):
        loss_bce   = self.bce(logits_ord, ord_targets)   # smoothed hedef
        loss_focal = self.focal(logits_ce, ce_targets)
        return self.alpha * loss_bce + (1 - self.alpha) * loss_focal

ce_w        = 1.0 / counts.astype(np.float32)
ce_w        = ce_w / ce_w.sum() * NUM_CLASSES
ce_weight_t = torch.tensor(ce_w, device=device)

criterion = HybridLossLS(
    ce_weight=ce_weight_t,
    alpha=ALPHA,
    gamma=FOCAL_GAMMA,
    label_smoothing=LS_EPSILON,
)

# -----------------------
# Optimizer
# -----------------------
optimizer = torch.optim.AdamW(
    [
        {'params': model.backbone.parameters(), 'lr': BACKBONE_LR},
        {'params': model.head_ord.parameters(), 'lr': HEAD_LR},
        {'params': model.head_ce.parameters(),  'lr': HEAD_LR},
    ],
    weight_decay=WEIGHT_DECAY,
)

# -----------------------
# Scheduler
# -----------------------
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=[BACKBONE_LR, HEAD_LR, HEAD_LR],
    steps_per_epoch=len(train_loader),
    epochs=EPOCHS,
    pct_start=0.1,
    anneal_strategy='cos',
)

# -----------------------
# Yardımcı fonksiyonlar
# -----------------------
def probs_to_class(probs, thresholds):
    if isinstance(probs, np.ndarray):
        thr = np.array(thresholds, dtype=np.float32).reshape(1, -1)
        return (probs > thr).sum(axis=1).astype(np.int64)
    thr = torch.tensor(thresholds, device=probs.device, dtype=probs.dtype).view(1, -1)
    return (probs > thr).sum(dim=1).long()

def macro_f1_from_cm(cm):
    eps = 1e-9
    f1s = []
    for k in range(cm.shape[0]):
        tp   = cm[k, k]
        fp   = cm[:, k].sum() - tp
        fn   = cm[k, :].sum() - tp
        prec = tp / (tp + fp + eps)
        rec  = tp / (tp + fn + eps)
        f1s.append(2 * prec * rec / (prec + rec + eps))
    return float(np.mean(f1s))

@torch.no_grad()
def collect_probs(loader, mdl):
    mdl.eval()
    all_probs, all_labels, all_paths = [], [], []
    for images, _, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        logits_ord, _ = mdl(images)
        probs = torch.sigmoid(logits_ord)
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())
        all_paths.extend(paths)
    return torch.cat(all_probs), torch.cat(all_labels), all_paths

def evaluate_macro_f1(loader, mdl, thresholds=(0.5,)*NUM_ORDINAL_OUTPUTS):
    probs, labels, _ = collect_probs(loader, mdl)
    preds  = probs_to_class(probs, thresholds).numpy()
    labels = labels.numpy()
    cm     = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    return macro_f1_from_cm(cm)

def tune_thresholds(loader, mdl, grid):
    from itertools import product
    probs, labels, _ = collect_probs(loader, mdl)
    probs  = probs.numpy()
    labels = labels.numpy()
    best_thr, best_f1 = (0.5,) * NUM_ORDINAL_OUTPUTS, -1.0
    for thr in product(grid, repeat=NUM_ORDINAL_OUTPUTS):
        preds = probs_to_class(probs, thresholds=thr)
        cm    = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
        f1    = macro_f1_from_cm(cm)
        if f1 > best_f1:
            best_f1  = f1
            best_thr = tuple(float(x) for x in thr)
    return best_thr, best_f1

# -----------------------
# Train loop
# -----------------------
best_val_f1    = -1.0
best_epoch     = -1
bad_epochs     = 0
best_ckpt_path = RUNS_DIR / f'best_ordinal_seed{SEED}_ls.pt'
history        = {'train_loss': [], 'val_f1': []}

for epoch in range(EPOCHS):

    set_backbone_trainable(model, epoch >= FREEZE_EPOCHS)
    model.train()
    running_loss = 0.0

    for images, ordinal_targets, ce_targets, _ in train_loader:
        images          = images.to(device, non_blocking=True)
        ordinal_targets = ordinal_targets.to(device, non_blocking=True)
        ce_targets      = ce_targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits_ord, logits_ce = model(images)

        # ← ordinal_targets artık smoothed geliyor (Dataset'ten)
        loss = criterion(logits_ord, logits_ce, ordinal_targets, ce_targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * images.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    val_f1     = evaluate_macro_f1(val_loader, model)

    history['train_loss'].append(train_loss)
    history['val_f1'].append(val_f1)

    print(
        f'Epoch [{epoch+1:02d}/{EPOCHS}] | '
        f'train_loss={train_loss:.4f} | '
        f'val_macro_f1@0.5={val_f1:.4f}'
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch  = epoch + 1
        bad_epochs  = 0
        torch.save(model.state_dict(), best_ckpt_path)
        print(f'  -> Best model saved (epoch {best_epoch}, val_f1={best_val_f1:.4f})')
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f'Early stopping at epoch {epoch+1}')
            break

print(f'\nTraining done. Best epoch: {best_epoch}, best val_f1: {best_val_f1:.4f}')

# -----------------------
# En iyi modeli yükle
# -----------------------
model_eval = OrdinalNet(pretrained=False).to(device)
model_eval.load_state_dict(torch.load(best_ckpt_path, map_location=device))
print('Loaded best checkpoint:', best_ckpt_path)

# -----------------------
# Threshold tuning (VAL)
# -----------------------
print('\nThreshold tuning...')
best_thr, best_thr_f1 = tune_thresholds(val_loader, model_eval, THRESHOLD_GRID)
print('Best thresholds (VAL):', best_thr)
print('Best VAL macro_f1 (tuned):', round(best_thr_f1, 4))

thr_out = RUNS_DIR / f'best_thresholds_seed{SEED}_ls.txt'
with open(thr_out, 'w', encoding='utf-8') as f:
    f.write(f'seed={SEED}\n')
    f.write(f'ls_epsilon={LS_EPSILON}\n')
    f.write(f'ord_smooth={ORD_SMOOTH}\n')
    f.write(f'best_thr={best_thr}\n')
    f.write(f'best_val_macro_f1={best_thr_f1}\n')
print('Saved thresholds:', thr_out)

# -----------------------
# Test evaluate
# -----------------------
test_probs, test_y, test_paths = collect_probs(test_loader, model_eval)
test_pred = probs_to_class(test_probs, thresholds=best_thr).numpy()
test_y    = test_y.numpy()

print('\n=== Classification Report (Test) ===')
print(classification_report(test_y, test_pred, digits=4, zero_division=0))

cm = confusion_matrix(test_y, test_pred, labels=list(range(NUM_CLASSES)))
test_macro_f1 = macro_f1_from_cm(cm)
print(f'\n=== Test Macro F1: {test_macro_f1:.4f} ===')
print('\n=== Confusion Matrix (raw counts) ===')
print(cm)

# -----------------------
# Confusion matrix figürü
# -----------------------
ConfusionMatrixDisplay.from_predictions(
    test_y,
    test_pred,
    labels=list(range(NUM_CLASSES)),
    display_labels=[f'KL{i}' for i in range(NUM_CLASSES)],
    normalize='true',
    xticks_rotation=45,
)
plt.title(
    f'Label Smoothing (seed={SEED}, ε={LS_EPSILON})\n'
    f'Val F1={best_thr_f1:.4f} | Test F1={test_macro_f1:.4f}'
)
plt.tight_layout()
out_fig = RUNS_DIR / f'confusion_seed{SEED}_ls.png'
plt.savefig(out_fig, dpi=200)
print('\nSaved figure:', out_fig)

# -----------------------
# Yanlış tahminler
# -----------------------
wrong_idx = np.where(test_y != test_pred)[0]
wrong_df  = pd.DataFrame({
    'path':   [test_paths[i] for i in wrong_idx],
    'y_true': test_y[wrong_idx],
    'y_pred': test_pred[wrong_idx],
})
out_csv = RUNS_DIR / f'misclassified_seed{SEED}_ls.csv'
wrong_df.to_csv(out_csv, index=False)
print('Saved misclassified list:', out_csv)

# -----------------------
# Eğitim grafiği
# -----------------------
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(history['train_loss'], label='train_loss', color='tab:blue')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')

ax2 = ax1.twinx()
ax2.plot(history['val_f1'], label='val_macro_f1@0.5', color='tab:orange')
ax2.set_ylabel('Macro F1', color='tab:orange')
ax2.tick_params(axis='y', labelcolor='tab:orange')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
plt.title(f'Training History — Seed {SEED} + Label Smoothing (ε={LS_EPSILON})')
plt.tight_layout()
history_fig = RUNS_DIR / f'training_history_seed{SEED}_ls.png'
plt.savefig(history_fig, dpi=200)
print('Saved training history:', history_fig)

# -----------------------
# Özet
# -----------------------
summary = (
    f'\n{"="*55}\n'
    f'  LABEL SMOOTHING ÖZET\n'
    f'  seed={SEED} | LS_EPSILON={LS_EPSILON} | ORD_SMOOTH={ORD_SMOOTH}\n'
    f'  best_epoch={best_epoch}\n'
    f'  VAL macro F1 (tuned) : {best_thr_f1:.4f}\n'
    f'  TEST macro F1        : {test_macro_f1:.4f}\n'
    f'  [Baseline seed 52]   : val=0.6145 | test=0.5548\n'
    f'{"="*55}'
)
print(summary)

summary_path = BASE_DIR / 'runs' / 'experiment_summary.txt'
with open(summary_path, 'a', encoding='utf-8') as f:
    f.write(summary + '\n')
print('Appended to summary:', summary_path)

plt.show()