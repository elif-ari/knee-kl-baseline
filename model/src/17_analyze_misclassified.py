from pathlib import Path
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

# -----------------------
# SETTINGS
# -----------------------
IMG_SIZE = 224
BATCH_SIZE = 8
NUM_CLASSES = 5
THRESHOLDS = (0.5, 0.5, 0.5, 0.5)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
RUNS_DIR = BASE_DIR / 'runs'
RUNS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# -----------------------
# DATA
# -----------------------
test_df = pd.read_csv(DATA_DIR / 'test.csv')
print('Test size:', len(test_df))

# -----------------------
# TRANSFORMS
# -----------------------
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
        img_path = Path(row['path'])
        label = int(row['label'])

        if not img_path.is_absolute() and self.base_dir is not None:
            img_path = self.base_dir / img_path

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'Cannot read image: {img_path}')

        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long), str(img_path)

test_ds = KneeDataset(test_df, transform=eval_tf, base_dir=BASE_DIR)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# -----------------------
# MODEL
# -----------------------
class OrdinalNet(nn.Module):
    def __init__(self, backbone_name='tf_efficientnet_b0', pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim = self.backbone.num_features
        self.head = nn.Linear(feat_dim, NUM_CLASSES - 1)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)

def probs_to_class(probs: torch.Tensor, thresholds=THRESHOLDS) -> torch.Tensor:
    thr = torch.tensor(thresholds, device=probs.device).view(1, -1)
    return (probs > thr).sum(dim=1)

model = OrdinalNet(pretrained=False).to(device)
weights_path = RUNS_DIR / 'best_ordinal.pt'
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval()

print('✅ Loaded model:', weights_path)

# -----------------------
# INFERENCE
# -----------------------
records = []

with torch.no_grad():
    for images, labels, paths in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = probs_to_class(probs)

        for i in range(images.size(0)):
            records.append({
                'path': paths[i],
                'true_label': int(labels[i].item()),
                'pred_label': int(preds[i].item()),
                'correct': int(labels[i].item() == preds[i].item()),
                'threshold_prob_0': float(probs[i, 0].item()),
                'threshold_prob_1': float(probs[i, 1].item()),
                'threshold_prob_2': float(probs[i, 2].item()),
                'threshold_prob_3': float(probs[i, 3].item()),
            })

results_df = pd.DataFrame(records)

# -----------------------
# SAVE ALL RESULTS
# -----------------------
all_results_path = RUNS_DIR / 'ordinal_test_predictions.csv'
results_df.to_csv(all_results_path, index=False)

# -----------------------
# SAVE MISCLASSIFIED
# -----------------------
mis_df = results_df[results_df['correct'] == 0].copy()
mis_path = RUNS_DIR / 'ordinal_misclassified_detailed.csv'
mis_df.to_csv(mis_path, index=False)

# -----------------------
# SPECIAL FILTERS
# -----------------------
true2_pred0_df = results_df[
    (results_df['true_label'] == 2) &
    (results_df['pred_label'] == 0)
].copy()
true2_pred0_path = RUNS_DIR / 'ordinal_true2_pred0.csv'
true2_pred0_df.to_csv(true2_pred0_path, index=False)

true3_pred2_df = results_df[
    (results_df['true_label'] == 3) &
    (results_df['pred_label'] == 2)
].copy()
true3_pred2_path = RUNS_DIR / 'ordinal_true3_pred2.csv'
true3_pred2_df.to_csv(true3_pred2_path, index=False)

true1_pred0_df = results_df[
    (results_df['true_label'] == 1) &
    (results_df['pred_label'] == 0)
].copy()
true1_pred0_path = RUNS_DIR / 'ordinal_true1_pred0.csv'
true1_pred0_df.to_csv(true1_pred0_path, index=False)

# -----------------------
# SUMMARY
# -----------------------
print('\n=== SUMMARY ===')
print('All test predictions:', len(results_df))
print('Misclassified:', len(mis_df))
print('True 2 -> Pred 0:', len(true2_pred0_df))
print('True 3 -> Pred 2:', len(true3_pred2_df))
print('True 1 -> Pred 0:', len(true1_pred0_df))

print('\n✅ Saved:')
print(all_results_path)
print(mis_path)
print(true2_pred0_path)
print(true3_pred2_path)
print(true1_pred0_path)