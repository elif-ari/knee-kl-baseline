"""
Ensemble Inference — Seed 42 + 52 + 62
3 modelin sigmoid çıktılarını ortalayıp threshold tuning uygular.

Çalıştırma:
    python ensemble_inference.py
"""

from pathlib import Path
import warnings

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
from itertools import product

warnings.filterwarnings('ignore')

# -----------------------
# Ayarlar
# -----------------------
IMG_SIZE            = 224
BATCH_SIZE          = 32
NUM_CLASSES         = 5
NUM_ORDINAL_OUTPUTS = NUM_CLASSES - 1
BACKBONE_NAME       = 'tf_efficientnet_b3'

SEEDS         = [42, 52, 62]
THRESHOLD_GRID = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

# -----------------------
# Yollar
# -----------------------
BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / 'data'
RUNS_DIR  = BASE_DIR / 'runs'
OUT_DIR   = RUNS_DIR / 'ensemble'
OUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# -----------------------
# Normalize / Transform
# -----------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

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

        return img, torch.tensor(label, dtype=torch.long), str(img_path)

# -----------------------
# CSV yükle
# -----------------------
val_df  = pd.read_csv(DATA_DIR / 'val.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')

val_ds  = KneeDataset(val_df,  transform=eval_tf, base_dir=BASE_DIR)
test_ds = KneeDataset(test_df, transform=eval_tf, base_dir=BASE_DIR)

val_loader  = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -----------------------
# Model tanımı
# -----------------------
class OrdinalNet(nn.Module):
    def __init__(self, backbone_name=BACKBONE_NAME, pretrained=False):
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

# -----------------------
# Tek modelden sigmoid prob topla
# -----------------------
@torch.no_grad()
def collect_probs_single(loader, model):
    model.eval()
    all_probs, all_labels, all_paths = [], [], []
    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        logits_ord, _ = model(images)
        probs = torch.sigmoid(logits_ord)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
        all_paths.extend(paths)
    return (
        np.concatenate(all_probs,  axis=0),   # (N, 4)
        np.concatenate(all_labels, axis=0),   # (N,)
        all_paths,
    )

# -----------------------
# Tüm seed modellerini yükle ve prob topla
# -----------------------
def load_all_probs(loader):
    """Her seed modeli yükler, prob'ları döndürür: liste of (N,4) array"""
    probs_list = []
    labels_ref = None
    paths_ref  = None

    for seed in SEEDS:
        ckpt = RUNS_DIR / f'seed_{seed}' / f'best_ordinal_seed{seed}.pt'
        if not ckpt.exists():
            raise FileNotFoundError(
                f'Checkpoint bulunamadı: {ckpt}\n'
                f'Lütfen önce seed {seed} eğitimini tamamlayın.'
            )

        model = OrdinalNet(pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f'  Loaded seed {seed}: {ckpt.name}')

        probs, labels, paths = collect_probs_single(loader, model)
        probs_list.append(probs)

        if labels_ref is None:
            labels_ref = labels
            paths_ref  = paths

    return probs_list, labels_ref, paths_ref

# -----------------------
# Ortalama (mean ensemble)
# -----------------------
def ensemble_mean(probs_list):
    return np.mean(np.stack(probs_list, axis=0), axis=0)   # (N, 4)

# -----------------------
# Yardımcı: prob → sınıf
# -----------------------
def probs_to_class(probs, thresholds):
    thr = np.array(thresholds, dtype=np.float32).reshape(1, -1)
    return (probs > thr).sum(axis=1).astype(np.int64)

# -----------------------
# Macro F1
# -----------------------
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

# -----------------------
# Threshold tuning
# -----------------------
def tune_thresholds(probs, labels, grid):
    best_thr, best_f1 = (0.5,) * NUM_ORDINAL_OUTPUTS, -1.0
    for thr in product(grid, repeat=NUM_ORDINAL_OUTPUTS):
        preds = probs_to_class(probs, thresholds=thr)
        cm    = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
        f1    = macro_f1_from_cm(cm)
        if f1 > best_f1:
            best_f1  = f1
            best_thr = tuple(float(x) for x in thr)
    return best_thr, best_f1

# =============================================================
# ANA AKIŞ
# =============================================================

# --- VAL: prob topla ---
print('\n[1/4] Val set prob toplanıyor...')
val_probs_list, val_labels, _ = load_all_probs(val_loader)
val_probs_ensemble = ensemble_mean(val_probs_list)

# --- Threshold tuning (VAL üzerinde) ---
print('\n[2/4] Threshold tuning (VAL)...')
best_thr, best_val_f1 = tune_thresholds(
    val_probs_ensemble, val_labels, THRESHOLD_GRID
)
print(f'  Best thresholds : {best_thr}')
print(f'  Best VAL macro F1 (tuned): {best_val_f1:.4f}')

# Threshold kaydet
thr_path = OUT_DIR / 'ensemble_thresholds.txt'
with open(thr_path, 'w', encoding='utf-8') as f:
    f.write(f'seeds={SEEDS}\n')
    f.write(f'best_thr={best_thr}\n')
    f.write(f'best_val_macro_f1={best_val_f1:.4f}\n')
print('  Saved:', thr_path)

# --- TEST: prob topla ---
print('\n[3/4] Test set prob toplanıyor...')
test_probs_list, test_labels, test_paths = load_all_probs(test_loader)
test_probs_ensemble = ensemble_mean(test_probs_list)

# --- Test değerlendirme ---
print('\n[4/4] Test değerlendirme...')
test_preds = probs_to_class(test_probs_ensemble, thresholds=best_thr)

print('\n=== Classification Report (Test — Ensemble) ===')
print(classification_report(test_labels, test_preds, digits=4, zero_division=0))

cm = confusion_matrix(test_labels, test_preds, labels=list(range(NUM_CLASSES)))
test_macro_f1 = macro_f1_from_cm(cm)
print(f'=== Test Macro F1: {test_macro_f1:.4f} ===')
print('\n=== Confusion Matrix (raw counts) ===')
print(cm)

# --- Confusion matrix figürü ---
ConfusionMatrixDisplay.from_predictions(
    test_labels,
    test_preds,
    labels=list(range(NUM_CLASSES)),
    display_labels=[f'KL{i}' for i in range(NUM_CLASSES)],
    normalize='true',
    xticks_rotation=45,
)
plt.title(
    f'Ensemble (seed 42+52+62) — Confusion Matrix\n'
    f'Val F1={best_val_f1:.4f} | Test F1={test_macro_f1:.4f}'
)
plt.tight_layout()
fig_path = OUT_DIR / 'confusion_ensemble.png'
plt.savefig(fig_path, dpi=200)
print('\nSaved figure:', fig_path)

# --- Yanlış tahminler ---
wrong_idx = np.where(test_labels != test_preds)[0]
wrong_df  = pd.DataFrame({
    'path':   [test_paths[i] for i in wrong_idx],
    'y_true': test_labels[wrong_idx],
    'y_pred': test_preds[wrong_idx],
})
csv_path = OUT_DIR / 'ensemble_misclassified.csv'
wrong_df.to_csv(csv_path, index=False)
print('Saved misclassified list:', csv_path)

# --- Özet ---
summary = (
    f'\n{"="*55}\n'
    f'  ENSEMBLE ÖZET\n'
    f'  Seeds          : {SEEDS}\n'
    f'  Best thr (VAL) : {best_thr}\n'
    f'  VAL macro F1   : {best_val_f1:.4f}\n'
    f'  TEST macro F1  : {test_macro_f1:.4f}\n'
    f'{"="*55}'
)
print(summary)

summary_path = RUNS_DIR / 'seed_sweep_summary.txt'
with open(summary_path, 'a', encoding='utf-8') as f:
    f.write(summary + '\n')
print('Appended to summary:', summary_path)

plt.show()