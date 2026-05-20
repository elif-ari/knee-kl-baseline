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
IMG_SIZE    = 224
BATCH_SIZE  = 32
NUM_CLASSES = 5
NUM_ORDINAL_OUTPUTS = NUM_CLASSES - 1

EPOCHS        = 25
FREEZE_EPOCHS = 5          # KL1 için biraz daha uzun freeze

BACKBONE_NAME = 'tf_efficientnetv2_m'

HEAD_LR      = 3e-4
BACKBONE_LR  = 3e-5
WEIGHT_DECAY = 1e-4

ALPHA        = 0.5
FOCAL_GAMMA  = 2.0
PATIENCE     = 7

THRESHOLD_GRID = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

TTA_N = 8

# -----------------------
# Mixup ayarları
# -----------------------
MIXUP_ALPHA   = 0.4    # Beta dağılımı parametresi (0.2-0.4 arası önerilir)
MIXUP_PROB    = 0.5    # Her batch'de Mixup uygulama olasılığı

# -----------------------
# Seed
# Kullanım:
#   python 10_train_efficientnetv2_tta_mixup.py 42
#   python 10_train_efficientnetv2_tta_mixup.py 52
#   python 10_train_efficientnetv2_tta_mixup.py 62
# -----------------------
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 52

print(f'\n{"=" * 60}')
print(' EfficientNetV2-M + TTA + MIXUP ')
print(f' SEED        = {SEED}')
print(f' BACKBONE    = {BACKBONE_NAME}')
print(f' TTA_N       = {TTA_N}')
print(f' MIXUP_ALPHA = {MIXUP_ALPHA}')
print(f' MIXUP_PROB  = {MIXUP_PROB}')
print(f'{"=" * 60}\n')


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
RUNS_DIR = BASE_DIR / 'runs' / f'seed_{SEED}_effv2m_tta_mixup'
RUNS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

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
# Augmentations
# -----------------------
train_tf = A.Compose([
    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.7),
    A.RandomResizedCrop(
        size=(IMG_SIZE, IMG_SIZE),
        scale=(0.85, 1.0),
        ratio=(0.95, 1.05),
        p=1.0,
    ),
    A.HorizontalFlip(p=0.3),
    A.Rotate(limit=10, border_mode=cv2.BORDER_CONSTANT, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
    A.GaussNoise(var_limit=(5, 20), p=0.3),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

eval_tf = A.Compose([
    A.Resize(256, 256),
    A.CenterCrop(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

tta_tf = A.Compose([
    A.Resize(256, 256),
    A.RandomCrop(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=8, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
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
    def label_to_ordinal(label: int, num_classes: int = NUM_CLASSES):
        ordinal = np.zeros(num_classes - 1, dtype=np.float32)
        ordinal[:label] = 1.0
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


class KneeDatasetRaw(Dataset):
    """TTA için: ham numpy RGB döner, transform dışarıda uygulanır."""
    def __init__(self, df, base_dir: Path = None):
        self.df       = df.reset_index(drop=True)
        self.base_dir = base_dir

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

        return img, label, str(img_path)

# -----------------------
# WeightedRandomSampler
# -----------------------
class_weights_np = 1.0 / counts.astype(np.float32)
sample_weights   = class_weights_np[train_df['label'].values]
sample_weights_t = torch.DoubleTensor(sample_weights)

sampler = WeightedRandomSampler(
    weights     = sample_weights_t,
    num_samples = len(sample_weights_t),
    replacement = True,
)

# -----------------------
# DataLoaders
# -----------------------
train_ds = KneeDataset(train_df, transform=train_tf, base_dir=BASE_DIR)
val_ds   = KneeDataset(val_df,   transform=eval_tf,  base_dir=BASE_DIR)
test_ds  = KneeDataset(test_df,  transform=eval_tf,  base_dir=BASE_DIR)

val_raw_ds  = KneeDatasetRaw(val_df,  base_dir=BASE_DIR)
test_raw_ds = KneeDatasetRaw(test_df, base_dir=BASE_DIR)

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
val_raw_loader = DataLoader(
    val_raw_ds, batch_size=1, shuffle=False, num_workers=0,
)
test_raw_loader = DataLoader(
    test_raw_ds, batch_size=1, shuffle=False, num_workers=0,
)

# -----------------------
# Mixup fonksiyonu
# -----------------------
def mixup_data(images, ordinal_targets, ce_targets, alpha=MIXUP_ALPHA):
    """
    Batch içindeki örnekleri karıştırır.
    Dönüş: karışık görüntü, iki ordinal hedef, iki CE hedef, lambda
    """
    lam = np.random.beta(alpha, alpha)
    batch_size = images.size(0)
    idx = torch.randperm(batch_size, device=images.device)

    mixed_images = lam * images + (1 - lam) * images[idx]
    ord_a, ord_b = ordinal_targets, ordinal_targets[idx]
    ce_a,  ce_b  = ce_targets,      ce_targets[idx]

    return mixed_images, ord_a, ord_b, ce_a, ce_b, lam


def mixup_criterion(criterion_fn, logits_ord, logits_ce,
                    ord_a, ord_b, ce_a, ce_b, lam):
    """
    İki hedef için ayrı kayıp hesaplar, lambda ile ağırlıklandırır.
    criterion_fn: HybridLoss instance
    """
    loss_a = criterion_fn(logits_ord, logits_ce, ce_a,
                          ord_override=ord_a)
    loss_b = criterion_fn(logits_ord, logits_ce, ce_b,
                          ord_override=ord_b)
    return lam * loss_a + (1 - lam) * loss_b

# -----------------------
# Model
# -----------------------
class OrdinalNet(nn.Module):
    def __init__(self, backbone_name='tf_efficientnetv2_m', pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim      = self.backbone.num_features
        self.head_ord = nn.Linear(feat_dim, NUM_ORDINAL_OUTPUTS)
        self.head_ce  = nn.Linear(feat_dim, NUM_CLASSES)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head_ord(feats), self.head_ce(feats)


model = OrdinalNet(backbone_name=BACKBONE_NAME, pretrained=True).to(device)

# -----------------------
# Freeze / Unfreeze
# -----------------------
def set_backbone_trainable(m: nn.Module, trainable: bool):
    for p in m.backbone.parameters():
        p.requires_grad = trainable

# -----------------------
# Focal Loss
# -----------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

# -----------------------
# Hybrid Loss  (ord_override ile Mixup desteği)
# -----------------------
class HybridLoss(nn.Module):
    def __init__(self, ce_weight, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.bce   = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss(gamma=gamma, weight=ce_weight)

    def forward(self, logits_ord, logits_ce, ce_targets, ord_override=None):
        """
        ord_override: Mixup sırasında dışarıdan ordinal hedef verilirse kullanılır.
                      None ise ce_targets'tan otomatik türetilir (normal akış).
        """
        if ord_override is not None:
            ord_targets = ord_override
        else:
            ord_targets = (
                ce_targets.unsqueeze(1) >
                torch.arange(NUM_ORDINAL_OUTPUTS, device=ce_targets.device)
            ).float()

        loss_bce   = self.bce(logits_ord, ord_targets)
        loss_focal = self.focal(logits_ce, ce_targets)

        return self.alpha * loss_bce + (1 - self.alpha) * loss_focal


ce_w        = 1.0 / counts.astype(np.float32)
ce_w        = ce_w / ce_w.sum() * NUM_CLASSES
ce_weight_t = torch.tensor(ce_w, device=device)

criterion = HybridLoss(ce_weight=ce_weight_t, alpha=ALPHA, gamma=FOCAL_GAMMA)

# -----------------------
# Optimizer
# -----------------------
optimizer = torch.optim.AdamW(
    [
        {'params': model.backbone.parameters(), 'lr': BACKBONE_LR},
        {'params': model.head_ord.parameters(), 'lr': HEAD_LR},
        {'params': model.head_ce.parameters(), 'lr': HEAD_LR},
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
def probs_to_class(probs, thresholds=(0.5, 0.5, 0.5, 0.5)):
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


@torch.no_grad()
def collect_probs_tta(raw_loader, mdl, n_aug: int = TTA_N):
    mdl.eval()
    all_probs, all_labels, all_paths = [], [], []

    for img_np, label, path in raw_loader:
        img_np = img_np[0].numpy()
        label  = label[0].item()

        aug_probs = []
        for _ in range(n_aug):
            tensor = tta_tf(image=img_np)['image']
            tensor = tensor.unsqueeze(0).to(device)
            logits_ord, _ = mdl(tensor)
            prob = torch.sigmoid(logits_ord).squeeze(0).cpu()
            aug_probs.append(prob)

        mean_prob = torch.stack(aug_probs).mean(dim=0)
        all_probs.append(mean_prob)
        all_labels.append(torch.tensor(label, dtype=torch.long))
        all_paths.append(path[0])

    return torch.stack(all_probs), torch.stack(all_labels), all_paths


def evaluate_macro_f1(loader, mdl, thresholds=(0.5, 0.5, 0.5, 0.5)):
    probs, labels, _ = collect_probs(loader, mdl)
    preds  = probs_to_class(probs, thresholds).numpy()
    labels = labels.numpy()
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    return macro_f1_from_cm(cm)


def tune_thresholds(probs_np, labels_np, grid):
    from itertools import product

    best_thr = (0.5,) * NUM_ORDINAL_OUTPUTS
    best_f1  = -1.0

    for thr in product(grid, repeat=NUM_ORDINAL_OUTPUTS):
        preds = probs_to_class(probs_np, thresholds=thr)
        cm    = confusion_matrix(labels_np, preds, labels=list(range(NUM_CLASSES)))
        f1    = macro_f1_from_cm(cm)
        if f1 > best_f1:
            best_f1  = f1
            best_thr = tuple(float(x) for x in thr)

    return best_thr, best_f1

# -----------------------
# Train loop (Mixup dahil)
# -----------------------
best_val_f1    = -1.0
best_epoch     = -1
bad_epochs     = 0
best_ckpt_path = RUNS_DIR / f'best_ordinal_seed{SEED}_effv2m_tta_mixup.pt'

history = {'train_loss': [], 'val_f1': []}

for epoch in range(EPOCHS):
    set_backbone_trainable(model, epoch >= FREEZE_EPOCHS)

    model.train()
    running_loss = 0.0

    for images, ordinal_targets, ce_targets, _ in train_loader:
        images          = images.to(device, non_blocking=True)
        ordinal_targets = ordinal_targets.to(device, non_blocking=True)
        ce_targets      = ce_targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # ── Mixup kararı ──────────────────────────────────────────────
        use_mixup = (
            epoch >= FREEZE_EPOCHS          # backbone açıkken uygula
            and random.random() < MIXUP_PROB
        )

        if use_mixup:
            mixed_images, ord_a, ord_b, ce_a, ce_b, lam = mixup_data(
                images, ordinal_targets, ce_targets, alpha=MIXUP_ALPHA
            )
            logits_ord, logits_ce = model(mixed_images)
            loss = mixup_criterion(
                criterion, logits_ord, logits_ce,
                ord_a, ord_b, ce_a, ce_b, lam
            )
        else:
            logits_ord, logits_ce = model(images)
            loss = criterion(logits_ord, logits_ce, ce_targets)
        # ─────────────────────────────────────────────────────────────

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * images.size(0)

    train_loss = running_loss / len(train_loader.dataset)
    val_f1     = evaluate_macro_f1(val_loader, model)

    history['train_loss'].append(train_loss)
    history['val_f1'].append(val_f1)

    mixup_tag = '[MIX]' if epoch >= FREEZE_EPOCHS else '[freeze]'
    print(
        f'Epoch [{epoch + 1:02d}/{EPOCHS}] {mixup_tag} | '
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
            print(f'Early stopping at epoch {epoch + 1}')
            break

print(f'\nTraining done. Best epoch: {best_epoch}, best val_f1: {best_val_f1:.4f}')

# -----------------------
# En iyi modeli yükle
# -----------------------
model_eval = OrdinalNet(backbone_name=BACKBONE_NAME, pretrained=False).to(device)
model_eval.load_state_dict(torch.load(best_ckpt_path, map_location=device))
print('Loaded best checkpoint:', best_ckpt_path)

# -----------------------
# TTA + Threshold tuning (val üzerinde)
# -----------------------
print(f'\nTTA prob collection — VAL ({TTA_N} augmentations per image)...')
val_probs_tta, val_labels_tta, _ = collect_probs_tta(val_raw_loader, model_eval, n_aug=TTA_N)
val_probs_np  = val_probs_tta.numpy()
val_labels_np = val_labels_tta.numpy()

print('Threshold tuning on TTA val probs...')
best_thr, best_thr_f1 = tune_thresholds(val_probs_np, val_labels_np, THRESHOLD_GRID)
print('Best thresholds (VAL-TTA):', best_thr)
print('Best VAL macro_f1 (TTA+tuned):', round(best_thr_f1, 4))

thr_out = RUNS_DIR / f'best_thresholds_seed{SEED}_effv2m_tta_mixup.txt'
with open(thr_out, 'w', encoding='utf-8') as f:
    f.write(f'seed={SEED}\n')
    f.write(f'TTA_N={TTA_N}\n')
    f.write(f'MIXUP_ALPHA={MIXUP_ALPHA}\n')
    f.write(f'MIXUP_PROB={MIXUP_PROB}\n')
    f.write(f'best_thr={best_thr}\n')
    f.write(f'best_val_macro_f1_tta={best_thr_f1}\n')
print('Saved thresholds:', thr_out)

# -----------------------
# TTA — Test evaluate
# -----------------------
print(f'\nTTA prob collection — TEST ({TTA_N} augmentations per image)...')
test_probs_tta, test_labels_tta, test_paths = collect_probs_tta(
    test_raw_loader, model_eval, n_aug=TTA_N
)
test_pred_tta = probs_to_class(test_probs_tta.numpy(), thresholds=best_thr)
test_y        = test_labels_tta.numpy()

print('\n=== Classification Report (Test — TTA+Mixup) ===')
print(classification_report(test_y, test_pred_tta, digits=4, zero_division=0))

cm_tta        = confusion_matrix(test_y, test_pred_tta, labels=list(range(NUM_CLASSES)))
test_macro_f1 = macro_f1_from_cm(cm_tta)

print(f'\n=== Test Macro F1 (TTA+Mixup): {test_macro_f1:.4f} ===')
print('\n=== Confusion Matrix (raw counts) ===')
print(cm_tta)

# -----------------------
# Confusion matrix figürü
# -----------------------
ConfusionMatrixDisplay.from_predictions(
    test_y,
    test_pred_tta,
    labels=list(range(NUM_CLASSES)),
    display_labels=[f'KL{i}' for i in range(NUM_CLASSES)],
    normalize='true',
    xticks_rotation=45,
)
plt.title(
    f'EfficientNetV2-M + TTA + Mixup (Seed {SEED})\n'
    f'Val F1={best_thr_f1:.4f} | Test F1={test_macro_f1:.4f}'
)
plt.tight_layout()

out_fig = RUNS_DIR / f'confusion_seed{SEED}_effv2m_tta_mixup.png'
plt.savefig(out_fig, dpi=200)
print('\nSaved figure:', out_fig)

# -----------------------
# Yanlış tahminler
# -----------------------
wrong_idx = np.where(test_y != test_pred_tta)[0]
wrong_df  = pd.DataFrame({
    'path':   [test_paths[i] for i in wrong_idx],
    'y_true': test_y[wrong_idx],
    'y_pred': test_pred_tta[wrong_idx],
})
out_csv = RUNS_DIR / f'misclassified_seed{SEED}_effv2m_tta_mixup.csv'
wrong_df.to_csv(out_csv, index=False)
print('Saved misclassified list:', out_csv)

# -----------------------
# Eğitim grafiği
# -----------------------
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(history['train_loss'], label='train_loss', color='tab:blue')
ax1.axvline(x=FREEZE_EPOCHS - 0.5, color='gray', linestyle='--', alpha=0.6, label='mixup start')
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

plt.title(
    f'Training History — Seed {SEED} — '
    f'EfficientNetV2-M + TTA (n={TTA_N}) + Mixup (α={MIXUP_ALPHA})'
)
plt.tight_layout()

history_fig = RUNS_DIR / f'training_history_seed{SEED}_effv2m_tta_mixup.png'
plt.savefig(history_fig, dpi=200)
print('Saved training history:', history_fig)

# -----------------------
# Özet
# -----------------------
summary = (
    f'\n{"=" * 60}\n'
    f'  EfficientNetV2-M + TTA + MIXUP SUMMARY\n'
    f'  seed={SEED}  |  TTA_N={TTA_N}\n'
    f'  MIXUP_ALPHA={MIXUP_ALPHA}  |  MIXUP_PROB={MIXUP_PROB}\n'
    f'  best_epoch={best_epoch}\n'
    f'  VAL macro F1 (TTA+tuned) : {best_thr_f1:.4f}\n'
    f'  TEST macro F1 (TTA)      : {test_macro_f1:.4f}\n'
    f'{"=" * 60}'
)
print(summary)

summary_path = BASE_DIR / 'runs' / 'experiment_summary.txt'
with open(summary_path, 'a', encoding='utf-8') as f:
    f.write(summary + '\n')
print('Appended to summary:', summary_path)

plt.show()