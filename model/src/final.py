import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

# =========================================================
# PATHS
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / 'runs' / 'best_model_seed62_kaggle.pt'

# =========================================================
# CONFIG
# =========================================================
BACKBONE_NAME = 'tf_efficientnetv2_m'
IMG_SIZE = 300
NUM_CLASSES = 5
NUM_ORDINAL = NUM_CLASSES - 1

CLASS_NAMES = ['KL0', 'KL1', 'KL2', 'KL3', 'KL4']
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =========================================================
# TRANSFORM
# =========================================================
eval_tf = A.Compose([
    A.Resize(340, 340),
    A.CenterCrop(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

# =========================================================
# MODEL
# =========================================================
class OrdinalNet(nn.Module):
    def __init__(self, backbone_name, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        feat = self.backbone.num_features
        self.head_ord = nn.Linear(feat, NUM_ORDINAL)
        self.head_ce = nn.Linear(feat, NUM_CLASSES)

    def forward(self, x):
        f = self.backbone(x)
        return self.head_ord(f), self.head_ce(f)

# =========================================================
# HELPERS
# =========================================================
def load_image(image_path: str):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Resim okunamadi: {image_path}')
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

def preprocess_image(image_path: str):
    img = load_image(image_path)
    x = eval_tf(image=img)['image']
    return x.unsqueeze(0)

def probs_to_class(probs, thresholds):
    if isinstance(probs, np.ndarray):
        thr = np.array(thresholds, dtype=np.float32).reshape(1, -1)
        return (probs > thr).sum(axis=1).astype(np.int64)

    thr = torch.tensor(
        thresholds,
        device=probs.device,
        dtype=probs.dtype,
    ).view(1, -1)
    return (probs > thr).sum(dim=1).long()

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'Model dosyasi bulunamadi: {MODEL_PATH}')

    model = OrdinalNet(BACKBONE_NAME, pretrained=False).to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model

# =========================================================
# PREDICT
# =========================================================
@torch.no_grad()
def predict_single_image(image_path: str):
    model = load_model()
    x = preprocess_image(image_path).to(device)

    logits_ord, logits_ce = model(x)
    probs_ord = torch.sigmoid(logits_ord)

    fixed_thr = (0.5,) * NUM_ORDINAL
    pred_idx = probs_to_class(probs_ord, fixed_thr).item()

    result = {
        'image_path': image_path,
        'predicted_index': pred_idx,
        'predicted_label': CLASS_NAMES[pred_idx],
        'ordinal_probs': probs_ord.squeeze(0).cpu().tolist(),
        'fixed_thresholds': list(fixed_thr),
    }
    return result

# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Tahmin yapilacak goruntu yolu')
    args = parser.parse_args()

    result = predict_single_image(args.image)

    print('\n=== TAHMIN SONUCU ===')
    print(f"Goruntu: {result['image_path']}")
    print(f"Tahmin index: {result['predicted_index']}")
    print(f"Tahmin sinif: {result['predicted_label']}")
    print(f"Ordinal prob: {result['ordinal_probs']}")
    print(f"Thresholds: {result['fixed_thresholds']}")

if __name__ == '__main__':
    main()