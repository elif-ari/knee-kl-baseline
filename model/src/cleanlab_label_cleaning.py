"""
CleanLab ile Etiket Temizleme — Windows uyumlu versiyon
"""
import multiprocessing
 
def main():
    from pathlib import Path
    import warnings
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import timm
    import cv2
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from torch.utils.data import Dataset, DataLoader
 
    warnings.filterwarnings('ignore')
 
    # ==============================================================
    # CONFIG
    # ==============================================================
    BACKBONE_NAME = 'tf_efficientnetv2_m'
    NUM_CLASSES   = 5
    IMG_SIZE      = 224
    BATCH_SIZE    = 32
    NUM_WORKERS   = 0
    SEED          = 52
 
    CKPT_PATH = r"C:\ML_Projects\OSAIL_KL_Dataset\runs\seed_52_effv2m_tta\best_ordinal_seed52_effv2m_tta.pt"
    # ==============================================================
 
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
 
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / 'data'
    OUT_DIR  = BASE_DIR / 'runs' / 'cleanlab'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
 
    train_df = pd.read_csv(DATA_DIR / 'train.csv')
    print(f'Train size: {len(train_df)}')
    print('Class dist:\n', train_df['label'].value_counts().sort_index())
 
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)
 
    eval_tf = A.Compose([
        A.Resize(256, 256),
        A.CenterCrop(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
 
    class KneeDataset(Dataset):
        def __init__(self, df, transform=None):
            self.df        = df.reset_index(drop=True)
            self.transform = transform
 
        def __len__(self):
            return len(self.df)
 
        def __getitem__(self, idx):
            row      = self.df.iloc[idx]
            img_path = Path(row['path'])
            label    = int(row['label'])
 
            if not img_path.is_absolute():
                img_path = BASE_DIR / img_path
 
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f'Okunamayan görüntü: {img_path}')
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
 
            if self.transform:
                img = self.transform(image=img)['image']
 
            return img, torch.tensor(label, dtype=torch.long)
 
    class SimpleNet(nn.Module):
        def __init__(self, backbone_name, pretrained=True):
            super().__init__()
            self.backbone = timm.create_model(
                backbone_name, pretrained=pretrained, num_classes=0
            )
            self.head = nn.Linear(self.backbone.num_features, NUM_CLASSES)
 
        def forward(self, x):
            return self.head(self.backbone(x))
 
    # --- Inference ---
    print('\n[Secenek A] Checkpoint ile inference...')
    model = SimpleNet(BACKBONE_NAME, pretrained=False).to(device)
    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state, strict=False)
    print('  Checkpoint yuklendi (strict=False)')
 
    ds     = KneeDataset(train_df, transform=eval_tf)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS)
 
    model.eval()
    all_probs = []
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            images = images.to(device)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            if i % 5 == 0:
                print(f'  Batch {i+1}/{len(loader)}...')
 
    pred_probs = np.vstack(all_probs)
    print(f'Prob shape: {pred_probs.shape}')
 
    # --- CleanLab ---
    print('\nCleanLab analizi basliyor (n_jobs=1, tek process)...')
    from cleanlab.filter import find_label_issues
    from cleanlab.rank   import get_label_quality_scores
 
    labels_np = train_df['label'].values.astype(int)
 
    label_issues_idx = find_label_issues(
        labels                   = labels_np,
        pred_probs               = pred_probs,
        return_indices_ranked_by = 'self_confidence',
        n_jobs                   = 1,
    )
 
    quality_scores = get_label_quality_scores(
        labels     = labels_np,
        pred_probs = pred_probs,
        
    )
 
    print(f'\nToplam egitim ornegi  : {len(train_df)}')
    print(f'Supeheli etiket sayisi: {len(label_issues_idx)}')
    print(f'Supheli oran          : {len(label_issues_idx)/len(train_df)*100:.1f}%')
 
    # --- Kaydet ---
    train_df_scored = train_df.copy()
    train_df_scored['label_quality_score'] = quality_scores
    train_df_scored['is_label_issue']      = False
    train_df_scored.loc[label_issues_idx, 'is_label_issue'] = True
 
    scored_csv = OUT_DIR / 'train_with_scores.csv'
    train_df_scored.to_csv(scored_csv, index=False)
    print(f'\nSkorlu CSV: {scored_csv}')
 
    low_quality = train_df_scored.nsmallest(50, 'label_quality_score')[
        ['path', 'label', 'label_quality_score', 'is_label_issue']
    ]
    print('\nEn supheli 20 ornek:')
    print(low_quality.head(20).to_string(index=False))
 
    low_q_csv = OUT_DIR / 'low_quality_samples.csv'
    low_quality.to_csv(low_q_csv, index=False)
    print(f'Dusuk kalite listesi: {low_q_csv}')
 
    # Strateji 1: suphelileri sil
    clean_drop = train_df_scored[~train_df_scored['is_label_issue']].copy()
    clean_drop = clean_drop.drop(columns=['label_quality_score', 'is_label_issue'])
    drop_csv   = OUT_DIR / 'clean_train_drop.csv'
    clean_drop.to_csv(drop_csv, index=False)
    print(f'\n[Drop]    Temiz train ({len(clean_drop)} ornek): {drop_csv}')
 
    # Strateji 2: suphelileri yeniden etiketle
    suggested = np.argmax(pred_probs, axis=1)
    clean_relabel = train_df_scored.copy()
    clean_relabel.loc[label_issues_idx, 'label'] = suggested[label_issues_idx]
    clean_relabel = clean_relabel.drop(columns=['label_quality_score', 'is_label_issue'])
    relabel_csv   = OUT_DIR / 'clean_train_relabel.csv'
    clean_relabel.to_csv(relabel_csv, index=False)
    print(f'[Relabel] Temiz train ({len(clean_relabel)} ornek): {relabel_csv}')
 
    print('\n' + '=' * 50)
    print('Sinif bazli supheli etiket dagilimi:')
    issue_df = train_df_scored[train_df_scored['is_label_issue']]
    for cls in range(NUM_CLASSES):
        n_total = (train_df_scored['label'] == cls).sum()
        n_issue = (issue_df['label'] == cls).sum()
        print(f'  KL{cls}: {n_issue}/{n_total} ({n_issue/max(n_total,1)*100:.1f}%)')
 
    print('\nBitti! runs/cleanlab/ klasorunu kontrol et.')
    print('Sonraki adim: clean_train_relabel.csv ile egitimi tekrarla.')
 
 
if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
 