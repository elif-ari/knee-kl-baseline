import os
import gc
import cv2
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from itertools import product

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

warnings.filterwarnings('ignore')

# =========================================================
# AYARLAR
# =========================================================
BASE_DIR = Path(r'C:\ML_Projects\OSAIL_KL_Dataset\data')
WORK_DIR = Path(r'C:\ML_Projects\OSAIL_KL_Dataset\runs')
WORK_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE_NAME = 'tf_efficientnetv2_m'
OOF_BACKBONE_NAME = 'resnet50'

IMG_SIZE = 300
BATCH_SIZE = 16
NUM_CLASSES = 5
NUM_ORDINAL = NUM_CLASSES - 1

EPOCHS = 40
FREEZE_EPOCHS = 4
PATIENCE = 10

HEAD_LR = 3e-4
BACKBONE_LR = 3e-5
WEIGHT_DECAY = 1e-4

ALPHA = 0.5
FOCAL_GAMMA = 2.0

N_FOLDS = 5
OOF_EPOCHS = 5

TTA_N = 10
SEED = 62

THRESHOLD_GRID = [i / 20 for i in range(4, 17)]  # 0.20 -> 0.80

# Windows'ta daha stabil olsun diye 0
NUM_WORKERS = 0

DROP_RATIO = 0.20
PROTECT_KL4 = True
PROTECT_KL3 = True

MIN_THR_GAIN = 999  # threshold tuning final secimde kapali, fixed 0.5 kullan

# =========================================================
# CUDA
# =========================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass


def seed_everything(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


seed_everything(SEED)

# =========================================================
# PATH DUZELTME
# =========================================================
def fix_path(p):
    p = str(p).strip()

    # Windows absolute path ise oldugu gibi bırak
    if len(p) > 1 and p[1] == ':':
        return p

    p = p.replace('\\', '/')

    # Kaggle /data/... formundan kalan path varsa temizle
    if '/data/' in p:
        p = p.split('/data/', 1)[1]

    return p.lstrip('/')


# =========================================================
# CSV
# =========================================================
train_df = pd.read_csv(BASE_DIR / 'train.csv')
val_df = pd.read_csv(BASE_DIR / 'val.csv')
test_df = pd.read_csv(BASE_DIR / 'test.csv')

for df in [train_df, val_df, test_df]:
    df['path'] = df['path'].apply(fix_path)

print(f'Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}')
print(train_df['label'].value_counts().sort_index())

sample_raw = str(train_df.iloc[0]['path'])
sample_path = Path(sample_raw) if Path(sample_raw).is_absolute() else (BASE_DIR / sample_raw)
print('Sample path:', sample_path)
print('Sample path exists:', sample_path.exists())

# =========================================================
# AUGMENTATION
# =========================================================
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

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
    A.RandomBrightnessContrast(
        brightness_limit=0.15,
        contrast_limit=0.15,
        p=0.35,
    ),
    A.GaussNoise(var_limit=(5, 20), p=0.25),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

eval_tf = A.Compose([
    A.Resize(340, 340),
    A.CenterCrop(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

tta_tf = A.Compose([
    A.Resize(340, 340),
    A.RandomCrop(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=8, border_mode=cv2.BORDER_REFLECT_101, p=0.4),
    A.RandomBrightnessContrast(
        brightness_limit=0.10,
        contrast_limit=0.10,
        p=0.25,
    ),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

# =========================================================
# DATASET
# =========================================================
def resolve_image_path(raw_path: str) -> Path:
    p = Path(str(raw_path))
    if p.is_absolute():
        return p
    return BASE_DIR / str(raw_path).replace('\\', '/').lstrip('/')


def load_image(path_str):
    img = cv2.imread(str(path_str), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path_str)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


class KneeDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    @staticmethod
    def label_to_ordinal(label):
        arr = np.zeros(NUM_ORDINAL, dtype=np.float32)
        arr[:label] = 1.0
        return arr

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = resolve_image_path(row['path'])
        img = load_image(path)
        label = int(row['label'])

        if self.transform:
            img = self.transform(image=img)['image']

        return (
            img,
            torch.tensor(self.label_to_ordinal(label), dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
            str(path),
        )


class KneeDatasetRaw(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = resolve_image_path(row['path'])
        return load_image(path), int(row['label']), str(path)


# =========================================================
# MODEL
# =========================================================
class SimpleNet(nn.Module):
    def __init__(self, backbone_name, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, NUM_CLASSES)

    def forward(self, x):
        return self.head(self.backbone(x))


class OrdinalNet(nn.Module):
    def __init__(self, backbone_name, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        feat = self.backbone.num_features
        self.head_ord = nn.Linear(feat, NUM_ORDINAL)
        self.head_ce = nn.Linear(feat, NUM_CLASSES)

    def forward(self, x):
        f = self.backbone(x)
        return self.head_ord(f), self.head_ce(f)


def set_backbone_trainable(m, trainable):
    for p in m.backbone.parameters():
        p.requires_grad = trainable


# =========================================================
# LOSS
# =========================================================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()


class HybridLoss(nn.Module):
    def __init__(self, ce_weight, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss(gamma=gamma, weight=ce_weight)

    def forward(self, logits_ord, logits_ce, targets):
        ord_t = (
            targets.unsqueeze(1) >
            torch.arange(NUM_ORDINAL, device=targets.device)
        ).float()
        return (
            self.alpha * self.bce(logits_ord, ord_t)
            + (1 - self.alpha) * self.focal(logits_ce, targets)
        )


# =========================================================
# UTILS
# =========================================================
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
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        f1s.append(2 * p * r / (p + r + eps))
    return float(np.mean(f1s))


def tune_thresholds(probs_np, labels_np, grid):
    best_thr = (0.5,) * NUM_ORDINAL
    best_f1 = -1.0
    for thr in product(grid, repeat=NUM_ORDINAL):
        preds = probs_to_class(probs_np, thr)
        cm = confusion_matrix(labels_np, preds, labels=list(range(NUM_CLASSES)))
        f1 = macro_f1_from_cm(cm)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = tuple(float(x) for x in thr)
    return best_thr, best_f1


@torch.no_grad()
def collect_probs(loader, mdl):
    mdl.eval()
    all_p, all_l, all_paths = [], [], []
    for images, _, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        lo, _ = mdl(images)
        all_p.append(torch.sigmoid(lo).cpu())
        all_l.append(labels.cpu())
        all_paths.extend(paths)
    return torch.cat(all_p), torch.cat(all_l), all_paths


@torch.no_grad()
def collect_probs_tta(raw_loader, mdl, n_aug=TTA_N):
    mdl.eval()
    all_p, all_l, all_paths = [], [], []
    for img_np, label, path in raw_loader:
        img_np = img_np[0].numpy()
        label = label[0].item()
        probs = []
        for _ in range(n_aug):
            x = tta_tf(image=img_np)['image'].unsqueeze(0).to(device)
            lo, _ = mdl(x)
            probs.append(torch.sigmoid(lo).squeeze(0).cpu())
        all_p.append(torch.stack(probs).mean(0))
        all_l.append(torch.tensor(label, dtype=torch.long))
        all_paths.append(path[0])
    return torch.stack(all_p), torch.stack(all_l), all_paths


def evaluate_f1(loader, mdl, thr=(0.5,) * NUM_ORDINAL):
    probs, labels, _ = collect_probs(loader, mdl)
    preds = probs_to_class(probs, thr).numpy()
    cm = confusion_matrix(labels.numpy(), preds, labels=list(range(NUM_CLASSES)))
    return macro_f1_from_cm(cm)


# =========================================================
# ADIM 1 — OOF + CLEANLAB
# =========================================================
print('\n' + '=' * 60)
print('ADIM 1 — OOF CleanLab (5-Fold, ResNet50)')
print('=' * 60)

labels_arr = train_df['label'].values.astype(int)
oof_probs = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32)
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=52)

for fold, (tr_idx, vl_idx) in enumerate(skf.split(np.zeros(len(train_df)), labels_arr), 1):
    print(f'\n--- Fold {fold}/{N_FOLDS} ---')
    fold_train = train_df.iloc[tr_idx].reset_index(drop=True)
    fold_val = train_df.iloc[vl_idx].reset_index(drop=True)

    counts_f = np.bincount(fold_train['label'].values, minlength=NUM_CLASSES)
    cw = 1.0 / (counts_f + 1e-6)
    cw = cw / cw.sum() * NUM_CLASSES
    cw_t = torch.tensor(cw, dtype=torch.float32, device=device)

    tr_ds = KneeDataset(fold_train, transform=train_tf)
    vl_ds = KneeDataset(fold_val, transform=eval_tf)
    tr_ld = DataLoader(
        tr_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    vl_ld = DataLoader(
        vl_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    m = SimpleNet(OOF_BACKBONE_NAME, pretrained=True).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=3e-4,
        steps_per_epoch=len(tr_ld),
        epochs=OOF_EPOCHS,
        pct_start=0.1,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    for ep in range(OOF_EPOCHS):
        m.train()
        total = 0.0
        for imgs, _, lbls, _ in tr_ld:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                loss = F.cross_entropy(m(imgs), lbls, weight=cw_t)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            total += loss.item()

        print(f'  Ep {ep + 1}/{OOF_EPOCHS} loss={total / len(tr_ld):.4f}')

    m.eval()
    fp = []
    with torch.no_grad():
        for imgs, _, _, _ in vl_ld:
            p = torch.softmax(m(imgs.to(device)), dim=1).cpu().numpy()
            fp.append(p)
    oof_probs[vl_idx] = np.vstack(fp)
    print(f'  Fold {fold} tamamlandi.')

    del m, opt, sch, scaler, tr_ds, vl_ds, tr_ld, vl_ld
    gc.collect()
    torch.cuda.empty_cache()

print('OOF prob shape:', oof_probs.shape)

label_issues_idx = find_label_issues(
    labels=labels_arr,
    pred_probs=oof_probs,
    return_indices_ranked_by='self_confidence',
    n_jobs=1,
)
quality_scores = get_label_quality_scores(labels=labels_arr, pred_probs=oof_probs)

print(f'\nToplam: {len(train_df)} | Supheli: {len(label_issues_idx)} ({100 * len(label_issues_idx) / len(train_df):.1f}%)')

train_df_scored = train_df.copy()
train_df_scored['label_quality_score'] = quality_scores
train_df_scored['is_label_issue'] = False
train_df_scored.loc[label_issues_idx, 'is_label_issue'] = True

issue_df = train_df_scored[train_df_scored['is_label_issue']].copy()

for cls in range(NUM_CLASSES):
    n_tot = (train_df_scored['label'] == cls).sum()
    n_iss = (issue_df['label'] == cls).sum()
    print(f'  KL{cls}: {n_iss}/{n_tot} ({100 * n_iss / max(n_tot, 1):.1f}%)')

protected_classes = []
if PROTECT_KL4:
    protected_classes.append(4)
if PROTECT_KL3:
    protected_classes.append(3)

print(f'\nKorunan siniflar: {protected_classes}')

issue_df_droppable = issue_df[~issue_df['label'].isin(protected_classes)]
drop_n = int(len(issue_df_droppable) * DROP_RATIO)

worst_issue_idx = (
    issue_df_droppable
    .sort_values('label_quality_score', ascending=True)
    .head(drop_n)
    .index
)

clean_df = train_df_scored.drop(index=worst_issue_idx).copy()
clean_df = clean_df.drop(columns=['label_quality_score', 'is_label_issue']).reset_index(drop=True)
clean_df.to_csv(WORK_DIR / 'clean_train.csv', index=False)

print(f'Silinecek ornek    : {drop_n}')
print(f'Temiz train toplam : {len(clean_df)}')
print(clean_df['label'].value_counts().sort_index())

# =========================================================
# ADIM 2 — DATA PREP
# =========================================================
print('\n' + '=' * 60)
print('ADIM 2 — Data Prep')
print('=' * 60)

counts = clean_df['label'].value_counts().sort_index().values.astype(np.int64)
print('Counts:', counts)

sw = 1.0 / counts.astype(np.float32)
sw_arr = sw[clean_df['label'].values]
sampler = WeightedRandomSampler(torch.DoubleTensor(sw_arr), len(sw_arr), replacement=True)

ce_w = 1.0 / counts.astype(np.float32)
ce_w = ce_w / ce_w.sum() * NUM_CLASSES
ce_weight_t = torch.tensor(ce_w, dtype=torch.float32, device=device)

train_ds = KneeDataset(clean_df, transform=train_tf)
val_ds = KneeDataset(val_df, transform=eval_tf)
test_ds = KneeDataset(test_df, transform=eval_tf)
val_raw = KneeDatasetRaw(val_df)
test_raw = KneeDatasetRaw(test_df)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)
val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)
test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)
val_raw_loader = DataLoader(
    val_raw,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)
test_raw_loader = DataLoader(
    test_raw,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

# =========================================================
# ADIM 3 — EGITIM (SEED 62)
# =========================================================
print('\n' + '=' * 60)
print(f'ADIM 3 — OrdinalNet Egitim (Seed {SEED})')
print('=' * 60)

seed_everything(SEED)

model = OrdinalNet(BACKBONE_NAME, pretrained=True).to(device)
criterion = HybridLoss(ce_weight=ce_weight_t, alpha=ALPHA, gamma=FOCAL_GAMMA)

optimizer = torch.optim.AdamW([
    {'params': model.backbone.parameters(), 'lr': BACKBONE_LR},
    {'params': model.head_ord.parameters(), 'lr': HEAD_LR},
    {'params': model.head_ce.parameters(), 'lr': HEAD_LR},
], weight_decay=WEIGHT_DECAY)

scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=[BACKBONE_LR, HEAD_LR, HEAD_LR],
    steps_per_epoch=len(train_loader),
    epochs=EPOCHS,
    pct_start=0.1,
    anneal_strategy='cos',
)
scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

best_val_f1 = -1.0
best_epoch = -1
bad_epochs = 0
ckpt_path = WORK_DIR / f'best_model_seed{SEED}.pt'
history = {'train_loss': [], 'val_f1': []}

for epoch in range(EPOCHS):
    set_backbone_trainable(model, epoch >= FREEZE_EPOCHS)
    model.train()
    running = 0.0

    for images, _, labels, _ in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            lo, lc = model(images)
            loss = criterion(lo, lc, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running += loss.item() * images.size(0)

    tl = running / len(train_loader.dataset)
    vf = evaluate_f1(val_loader, model)
    history['train_loss'].append(tl)
    history['val_f1'].append(vf)

    tag = '[freeze]' if epoch < FREEZE_EPOCHS else '[full]'
    print(f'Epoch [{epoch + 1:02d}/{EPOCHS}] {tag} loss={tl:.4f} | val_f1={vf:.4f}')

    if vf > best_val_f1:
        best_val_f1 = vf
        best_epoch = epoch + 1
        bad_epochs = 0
        torch.save(model.state_dict(), ckpt_path)
        print(f'  -> Best saved (ep {best_epoch}, f1={best_val_f1:.4f})')
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f'Early stop at epoch {epoch + 1}')
            break

print(f'\nBest epoch: {best_epoch} | best val_f1: {best_val_f1:.4f}')

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(history['train_loss'], color='tab:blue', label='train_loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color='tab:blue')

ax2 = ax1.twinx()
ax2.plot(history['val_f1'], color='tab:orange', label='val_f1')
ax2.set_ylabel('Val F1', color='tab:orange')
ax2.axhline(
    y=best_val_f1,
    color='red',
    linestyle='--',
    alpha=0.5,
    label=f'Best={best_val_f1:.4f}',
)

plt.title(f'Seed {SEED} | DROP={DROP_RATIO} | KL3+KL4 Korumali')
plt.tight_layout()
plt.savefig(WORK_DIR / f'training_history_seed{SEED}.png', dpi=150)
plt.show()

# =========================================================
# ADIM 4 — TTA + FIXED 0.5 DEGERLENDIRME
# =========================================================
print('\n' + '=' * 60)
print('ADIM 4 — TTA Degerlendirme (Fixed 0.5)')
print('=' * 60)

best_model = OrdinalNet(BACKBONE_NAME, pretrained=False).to(device)
best_model.load_state_dict(torch.load(ckpt_path, map_location=device))

print(f'Val TTA ({TTA_N} aug per image)...')
val_probs, val_labels, _ = collect_probs_tta(val_raw_loader, best_model, n_aug=TTA_N)

print(f'Test TTA ({TTA_N} aug per image)...')
test_probs, test_labels, test_paths = collect_probs_tta(test_raw_loader, best_model, n_aug=TTA_N)

fixed_thr = (0.5,) * NUM_ORDINAL
test_y = test_labels.numpy()

test_pred_fixed = probs_to_class(test_probs.numpy(), fixed_thr)
cm_fixed = confusion_matrix(test_y, test_pred_fixed, labels=list(range(NUM_CLASSES)))
test_f1_fixed = macro_f1_from_cm(cm_fixed)

print('Threshold tuning (sadece referans)...')
best_thr, tuned_val_f1 = tune_thresholds(val_probs.numpy(), val_labels.numpy(), THRESHOLD_GRID)
test_pred_tuned = probs_to_class(test_probs.numpy(), best_thr)
cm_tuned = confusion_matrix(test_y, test_pred_tuned, labels=list(range(NUM_CLASSES)))
test_f1_tuned = macro_f1_from_cm(cm_tuned)

val_pred_fixed = probs_to_class(val_probs.numpy(), fixed_thr)
cm_val_fixed = confusion_matrix(val_labels.numpy(), val_pred_fixed, labels=list(range(NUM_CLASSES)))
val_f1_fixed = macro_f1_from_cm(cm_val_fixed)

print(f'\nVAL  F1 (fixed 0.5) : {val_f1_fixed:.4f}')
print(f'VAL  F1 (tuned)     : {tuned_val_f1:.4f}  {best_thr}')
print(f'TEST F1 (fixed 0.5) : {test_f1_fixed:.4f}  <-- FINAL')
print(f'TEST F1 (tuned ref) : {test_f1_tuned:.4f}')

print('\n=== Classification Report (Fixed 0.5) ===')
print(classification_report(test_y, test_pred_fixed, digits=4, zero_division=0))
print(cm_fixed)

ConfusionMatrixDisplay.from_predictions(
    test_y,
    test_pred_fixed,
    labels=list(range(NUM_CLASSES)),
    display_labels=[f'KL{i}' for i in range(NUM_CLASSES)],
    normalize='true',
    xticks_rotation=45,
)
plt.title(
    f'OOF CleanLab + Partial Drop (ratio={DROP_RATIO})\n'
    f'KL3+KL4 Korumali | Seed={SEED} | Test F1={test_f1_fixed:.4f}'
)
plt.tight_layout()
plt.savefig(WORK_DIR / 'confusion_matrix.png', dpi=150)
plt.show()

wrong_idx = np.where(test_y != test_pred_fixed)[0]
pd.DataFrame({
    'path': [test_paths[i] for i in wrong_idx],
    'y_true': test_y[wrong_idx],
    'y_pred': test_pred_fixed[wrong_idx],
}).to_csv(WORK_DIR / 'misclassified.csv', index=False)

with open(WORK_DIR / 'results.txt', 'w') as f:
    f.write(f'SEED={SEED}\n')
    f.write(f'best_epoch={best_epoch}\n')
    f.write(f'TTA_N={TTA_N}\n')
    f.write(f'DROP_RATIO={DROP_RATIO}\n')
    f.write(f'PROTECT_KL3={PROTECT_KL3}\n')
    f.write(f'PROTECT_KL4={PROTECT_KL4}\n')
    f.write(f'VAL_F1_fixed={val_f1_fixed:.6f}\n')
    f.write(f'VAL_F1_tuned={tuned_val_f1:.6f}\n')
    f.write(f'TEST_F1_fixed={test_f1_fixed:.6f}\n')
    f.write(f'TEST_F1_tuned={test_f1_tuned:.6f}\n')
    f.write(f'FINAL_TEST_F1={test_f1_fixed:.6f}\n')

print('\n' + '=' * 60)
print('FINAL SUMMARY')
print(f'  Seed            : {SEED}')
print(f'  Best epoch      : {best_epoch}')
print(f'  TTA_N           : {TTA_N}')
print(f'  DROP_RATIO      : {DROP_RATIO}')
print(f'  Korunan siniflar: {protected_classes}')
print(f'  VAL  F1 fixed   : {val_f1_fixed:.4f}')
print(f'  VAL  F1 tuned   : {tuned_val_f1:.4f}')
print(f'  TEST F1 fixed   : {test_f1_fixed:.4f}')
print(f'  TEST F1 tuned   : {test_f1_tuned:.4f}')
print(f'  FINAL TEST F1   : {test_f1_fixed:.4f}')
print('=' * 60)