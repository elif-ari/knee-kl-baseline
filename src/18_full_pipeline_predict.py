from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
import timm
import joblib

# -----------------------
# SETTINGS
# -----------------------
IMG_SIZE = 224
NUM_CLASSES = 5
THRESHOLDS = (0.5, 0.5, 0.5, 0.5)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / 'runs'
OUTPUT_DIR = RUNS_DIR / 'full_pipeline'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# -----------------------
# ORDINAL MODEL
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


def ordinal_thresholds_to_class_probs(q: np.ndarray) -> np.ndarray:
    """
    q = [q0, q1, q2, q3]
    qk = P(y > k)

    Output:
    [p_kl0, p_kl1, p_kl2, p_kl3, p_kl4]
    """
    p0 = 1.0 - q[0]
    p1 = q[0] - q[1]
    p2 = q[1] - q[2]
    p3 = q[2] - q[3]
    p4 = q[3]

    probs = np.array([p0, p1, p2, p3, p4], dtype=np.float32)
    probs = np.clip(probs, 0.0, 1.0)

    s = probs.sum()
    if s > 0:
        probs = probs / s

    return probs


# -----------------------
# IMAGE PREPROCESS
# -----------------------
eval_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_image_tensor(image_path: Path) -> torch.Tensor:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')

    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    x = eval_tf(img).unsqueeze(0).to(device)
    return x


def load_display_image(image_path: Path) -> np.ndarray:
    img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')

    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    img_rgb = cv2.resize(img_rgb, (256, 256))
    start = (256 - IMG_SIZE) // 2
    img_rgb = img_rgb[start:start + IMG_SIZE, start:start + IMG_SIZE]

    return img_rgb


# -----------------------
# GRAD-CAM
# -----------------------
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inputs, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x: torch.Tensor, target_idx: int) -> np.ndarray:
        self.model.zero_grad()

        logits = self.model(x)
        score = logits[0, target_idx]
        score.backward(retain_graph=True)

        grads = self.gradients[0]
        acts = self.activations[0]

        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0)

        cam = torch.relu(cam)
        cam = cam ** 2  # heatmap'i biraz keskinleştir

        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam.detach().cpu().numpy()


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    heatmap = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap[heatmap < 0.3] = 0.0

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(heatmap_bgr, 0.5, img_bgr, 0.5, 0)

    return overlay, heatmap_bgr


def draw_text(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (8, 8), (260, 44), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (14, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


# -----------------------
# IMAGE -> KL + GRAD-CAM
# -----------------------
def predict_kl_from_image(image_path: Path, weights_path: Path):
    model = OrdinalNet(pretrained=False).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    x = load_image_tensor(image_path)
    display_img = load_display_image(image_path)

    target_layer = model.backbone.conv_head
    gradcam = GradCAM(model, target_layer)

    with torch.no_grad():
        logits = model(x)
        probs_tensor = torch.sigmoid(logits)
        threshold_probs = probs_tensor[0].cpu().numpy()
        pred_kl = int(probs_to_class(probs_tensor)[0].item())

    class_probs = ordinal_thresholds_to_class_probs(threshold_probs)

    cams = []
    for target_idx in range(NUM_CLASSES - 1):
        cam = gradcam.generate(x, target_idx)
        cams.append(cam)

    if pred_kl == 0:
        final_cam = cams[0]
    else:
        final_cam = np.mean(cams[:pred_kl], axis=0)

    overlay, raw_heatmap = overlay_heatmap(display_img, final_cam)
    overlay = draw_text(overlay, f'Predicted KL: {pred_kl}')

    stem = image_path.stem
    input_path = OUTPUT_DIR / f'{stem}_input.jpg'
    heatmap_path = OUTPUT_DIR / f'{stem}_heatmap.jpg'
    overlay_path = OUTPUT_DIR / f'{stem}_overlay.jpg'

    cv2.imwrite(str(input_path), cv2.cvtColor(display_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(heatmap_path), raw_heatmap)
    cv2.imwrite(str(overlay_path), overlay)

    return {
        'predicted_kl': pred_kl,
        'threshold_probs': threshold_probs,
        'class_probs': class_probs,
        'input_path': str(input_path),
        'heatmap_path': str(heatmap_path),
        'overlay_path': str(overlay_path),
    }


# -----------------------
# BUILD RECOVERY INPUT
# -----------------------
def build_recovery_input(
    age: int,
    sex: int,
    bmi: float,
    diabetes: int,
    smoker: int,
    predicted_kl: int,
    class_probs: np.ndarray,
):
    row = {
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'diabetes': diabetes,
        'smoker': smoker,
        'predicted_kl': predicted_kl,
        'p_kl0': float(class_probs[0]),
        'p_kl1': float(class_probs[1]),
        'p_kl2': float(class_probs[2]),
        'p_kl3': float(class_probs[3]),
        'p_kl4': float(class_probs[4]),
    }
    return row


# -----------------------
# RECOVERY PREDICTION
# -----------------------
def predict_recovery_days(model_path: Path, raw_row: dict):
    model = joblib.load(model_path)

    if not hasattr(model, 'feature_names_in_'):
        raise AttributeError(
            'Loaded recovery model does not expose feature_names_in_.'
        )

    expected_features = list(model.feature_names_in_)

    aligned_row = {}
    for col in expected_features:
        aligned_row[col] = raw_row.get(col, 0)

    df = pd.DataFrame([aligned_row], columns=expected_features)
    pred = float(model.predict(df)[0])

    return pred, df


# -----------------------
# MAIN
# -----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--age', type=int, required=True)
    parser.add_argument('--sex', type=int, required=True, help='0 or 1')
    parser.add_argument('--bmi', type=float, required=True)
    parser.add_argument('--diabetes', type=int, default=0, help='0 or 1')
    parser.add_argument('--smoker', type=int, default=0, help='0 or 1')
    parser.add_argument(
        '--ordinal-weights',
        type=str,
        default=str(RUNS_DIR / 'best_ordinal.pt'),
    )
    parser.add_argument(
        '--recovery-model',
        type=str,
        default=str(RUNS_DIR / 'rf_recovery.joblib'),
        help='rf_recovery.joblib veya xgb_recovery_synth.joblib',
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    ordinal_weights = Path(args.ordinal_weights)
    recovery_model_path = Path(args.recovery_model)

    if not image_path.is_absolute():
        image_path = BASE_DIR / image_path

    if not ordinal_weights.is_absolute():
        ordinal_weights = BASE_DIR / ordinal_weights

    if not recovery_model_path.is_absolute():
        recovery_model_path = BASE_DIR / recovery_model_path

    # 1) Image -> KL + Grad-CAM
    kl_result = predict_kl_from_image(image_path, ordinal_weights)

    predicted_kl = kl_result['predicted_kl']
    threshold_probs = kl_result['threshold_probs']
    class_probs = kl_result['class_probs']

    # 2) Recovery input
    recovery_row = build_recovery_input(
        age=args.age,
        sex=args.sex,
        bmi=args.bmi,
        diabetes=args.diabetes,
        smoker=args.smoker,
        predicted_kl=predicted_kl,
        class_probs=class_probs,
    )

    # 3) Recovery prediction
    recovery_days, recovery_df = predict_recovery_days(
        recovery_model_path,
        recovery_row,
    )

    # 4) Output
    print('\n=== IMAGE MODEL OUTPUT ===')
    print('Predicted KL:', predicted_kl)
    print('Threshold probs [q0,q1,q2,q3]:', np.round(threshold_probs, 4).tolist())
    print('Class probs [p_kl0..p_kl4]:', np.round(class_probs, 4).tolist())

    print('\n=== RECOVERY MODEL INPUT ===')
    print(recovery_df)

    print('\n=== FINAL OUTPUT ===')
    print('Predicted recovery days:', round(recovery_days, 1))

    print('\n=== GRAD-CAM OUTPUT ===')
    print('Saved input:', kl_result['input_path'])
    print('Saved heatmap:', kl_result['heatmap_path'])
    print('Saved overlay:', kl_result['overlay_path'])

    from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
import timm
import joblib

# -----------------------
# SETTINGS
# -----------------------
IMG_SIZE = 224
NUM_CLASSES = 5
THRESHOLDS = (0.5, 0.5, 0.5, 0.5)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / 'runs'
OUTPUT_DIR = RUNS_DIR / 'full_pipeline'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# -----------------------
# ORDINAL MODEL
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


def ordinal_thresholds_to_class_probs(q: np.ndarray) -> np.ndarray:
    """
    q = [q0, q1, q2, q3]
    qk = P(y > k)

    Output:
    [p_kl0, p_kl1, p_kl2, p_kl3, p_kl4]
    """
    p0 = 1.0 - q[0]
    p1 = q[0] - q[1]
    p2 = q[1] - q[2]
    p3 = q[2] - q[3]
    p4 = q[3]

    probs = np.array([p0, p1, p2, p3, p4], dtype=np.float32)
    probs = np.clip(probs, 0.0, 1.0)

    s = probs.sum()
    if s > 0:
        probs = probs / s

    return probs


# -----------------------
# IMAGE PREPROCESS
# -----------------------
eval_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_image_tensor(image_path: Path) -> torch.Tensor:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')

    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    x = eval_tf(img).unsqueeze(0).to(device)
    return x


def load_display_image(image_path: Path) -> np.ndarray:
    img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')

    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    img_rgb = cv2.resize(img_rgb, (256, 256))
    start = (256 - IMG_SIZE) // 2
    img_rgb = img_rgb[start:start + IMG_SIZE, start:start + IMG_SIZE]

    return img_rgb


# -----------------------
# GRAD-CAM
# -----------------------
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inputs, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x: torch.Tensor, target_idx: int) -> np.ndarray:
        self.model.zero_grad()

        logits = self.model(x)
        score = logits[0, target_idx]
        score.backward(retain_graph=True)

        grads = self.gradients[0]
        acts = self.activations[0]

        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0)

        cam = torch.relu(cam)
        cam = cam ** 2  # heatmap'i biraz keskinleştir

        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam.detach().cpu().numpy()


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    heatmap = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap[heatmap < 0.3] = 0.0

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(heatmap_bgr, 0.5, img_bgr, 0.5, 0)

    return overlay, heatmap_bgr


def draw_text(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (8, 8), (260, 44), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (14, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


# -----------------------
# IMAGE -> KL + GRAD-CAM
# -----------------------
def predict_kl_from_image(image_path: Path, weights_path: Path):
    model = OrdinalNet(pretrained=False).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    x = load_image_tensor(image_path)
    display_img = load_display_image(image_path)

    target_layer = model.backbone.conv_head
    gradcam = GradCAM(model, target_layer)

    with torch.no_grad():
        logits = model(x)
        probs_tensor = torch.sigmoid(logits)
        threshold_probs = probs_tensor[0].cpu().numpy()
        pred_kl = int(probs_to_class(probs_tensor)[0].item())

    class_probs = ordinal_thresholds_to_class_probs(threshold_probs)

    cams = []
    for target_idx in range(NUM_CLASSES - 1):
        cam = gradcam.generate(x, target_idx)
        cams.append(cam)

    if pred_kl == 0:
        final_cam = cams[0]
    else:
        final_cam = np.mean(cams[:pred_kl], axis=0)

    overlay, raw_heatmap = overlay_heatmap(display_img, final_cam)
    overlay = draw_text(overlay, f'Predicted KL: {pred_kl}')

    stem = image_path.stem
    input_path = OUTPUT_DIR / f'{stem}_input.jpg'
    heatmap_path = OUTPUT_DIR / f'{stem}_heatmap.jpg'
    overlay_path = OUTPUT_DIR / f'{stem}_overlay.jpg'

    cv2.imwrite(str(input_path), cv2.cvtColor(display_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(heatmap_path), raw_heatmap)
    cv2.imwrite(str(overlay_path), overlay)

    return {
        'predicted_kl': pred_kl,
        'threshold_probs': threshold_probs,
        'class_probs': class_probs,
        'input_path': str(input_path),
        'heatmap_path': str(heatmap_path),
        'overlay_path': str(overlay_path),
    }


# -----------------------
# BUILD RECOVERY INPUT
# -----------------------
def build_recovery_input(
    age: int,
    sex: int,
    bmi: float,
    diabetes: int,
    smoker: int,
    predicted_kl: int,
    class_probs: np.ndarray,
):
    row = {
        'age': age,
        'sex': sex,
        'bmi': bmi,
        'diabetes': diabetes,
        'smoker': smoker,
        'predicted_kl': predicted_kl,
        'p_kl0': float(class_probs[0]),
        'p_kl1': float(class_probs[1]),
        'p_kl2': float(class_probs[2]),
        'p_kl3': float(class_probs[3]),
        'p_kl4': float(class_probs[4]),
    }
    return row


# -----------------------
# RECOVERY PREDICTION
# -----------------------
def predict_recovery_days(model_path: Path, raw_row: dict):
    model = joblib.load(model_path)

    if not hasattr(model, 'feature_names_in_'):
        raise AttributeError(
            'Loaded recovery model does not expose feature_names_in_.'
        )

    expected_features = list(model.feature_names_in_)

    aligned_row = {}
    for col in expected_features:
        aligned_row[col] = raw_row.get(col, 0)

    df = pd.DataFrame([aligned_row], columns=expected_features)
    pred = float(model.predict(df)[0])

    return pred, df


# -----------------------
# MAIN
# -----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--age', type=int, required=True)
    parser.add_argument('--sex', type=int, required=True, help='0 or 1')
    parser.add_argument('--bmi', type=float, required=True)
    parser.add_argument('--diabetes', type=int, default=0, help='0 or 1')
    parser.add_argument('--smoker', type=int, default=0, help='0 or 1')
    parser.add_argument(
        '--ordinal-weights',
        type=str,
        default=str(RUNS_DIR / 'best_ordinal.pt'),
    )
    parser.add_argument(
        '--recovery-model',
        type=str,
        default=str(RUNS_DIR / 'rf_recovery.joblib'),
        help='rf_recovery.joblib veya xgb_recovery_synth.joblib',
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    ordinal_weights = Path(args.ordinal_weights)
    recovery_model_path = Path(args.recovery_model)

    if not image_path.is_absolute():
        image_path = BASE_DIR / image_path

    if not ordinal_weights.is_absolute():
        ordinal_weights = BASE_DIR / ordinal_weights

    if not recovery_model_path.is_absolute():
        recovery_model_path = BASE_DIR / recovery_model_path

    # 1) Image -> KL + Grad-CAM
    kl_result = predict_kl_from_image(image_path, ordinal_weights)

    predicted_kl = kl_result['predicted_kl']
    threshold_probs = kl_result['threshold_probs']
    class_probs = kl_result['class_probs']

    # 2) Recovery input
    recovery_row = build_recovery_input(
        age=args.age,
        sex=args.sex,
        bmi=args.bmi,
        diabetes=args.diabetes,
        smoker=args.smoker,
        predicted_kl=predicted_kl,
        class_probs=class_probs,
    )

    # 3) Recovery prediction
    recovery_days, recovery_df = predict_recovery_days(
        recovery_model_path,
        recovery_row,
    )

    # 4) Output
    print('\n=== IMAGE MODEL OUTPUT ===')
    print('Predicted KL:', predicted_kl)
    print('Threshold probs [q0,q1,q2,q3]:', np.round(threshold_probs, 4).tolist())
    print('Class probs [p_kl0..p_kl4]:', np.round(class_probs, 4).tolist())

    print('\n=== RECOVERY MODEL INPUT ===')
    print(recovery_df)

    print('\n=== FINAL OUTPUT ===')
    print('Predicted recovery days:', round(recovery_days, 1))

    print('\n=== GRAD-CAM OUTPUT ===')
    print('Saved input:', kl_result['input_path'])
    print('Saved heatmap:', kl_result['heatmap_path'])
    print('Saved overlay:', kl_result['overlay_path'])

    print('\n=== MODEL INFO ===')
    print('Recovery model:', recovery_model_path.name)
    print('Ordinal model:', ordinal_weights.name)


if __name__ == '__main__':
    main()