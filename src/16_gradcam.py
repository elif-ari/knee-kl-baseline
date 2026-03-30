from pathlib import Path
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
import timm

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
OUTPUT_DIR = RUNS_DIR / 'gradcam'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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


# -----------------------
# PREPROCESS
# -----------------------
eval_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_image_for_model(image_path: Path):
    img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')

    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    model_input = eval_tf(img_rgb).unsqueeze(0).to(device)

    # overlay için center crop sonrası görüntü
    display_img = cv2.resize(img_rgb, (256, 256))
    start = (256 - IMG_SIZE) // 2
    display_img = display_img[start:start + IMG_SIZE, start:start + IMG_SIZE]

    return model_input, display_img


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
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x: torch.Tensor, target_index: int):
        self.model.zero_grad()

        logits = self.model(x)  # shape: [1, 4]
        score = logits[0, target_index]
        score.backward(retain_graph=True)

        grads = self.gradients[0]      # [C, H, W]
        acts = self.activations[0]     # [C, H, W]

        weights = grads.mean(dim=(1, 2), keepdim=True)  # [C,1,1]
        cam = (weights * acts).sum(dim=0)               # [H,W]
        cam = torch.relu(cam)

        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam.cpu().numpy(), logits.detach()


def overlay_heatmap_on_image(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45):
    heatmap = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(heatmap, alpha, img_bgr, 1 - alpha, 0)
    return overlay, heatmap


def draw_text(img_bgr: np.ndarray, text: str):
    out = img_bgr.copy()
    cv2.rectangle(out, (8, 8), (210, 44), (0, 0, 0), -1)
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
# MAIN
# -----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Path to input X-ray image')
    parser.add_argument(
        '--weights',
        type=str,
        default=str(RUNS_DIR / 'best_ordinal.pt'),
        help='Path to trained ordinal model weights',
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    weights_path = Path(args.weights)

    if not image_path.is_absolute():
        image_path = BASE_DIR / image_path

    if not weights_path.is_absolute():
        weights_path = BASE_DIR / weights_path

    model = OrdinalNet(pretrained=False).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # EfficientNet son conv layer
    target_layer = model.backbone.conv_head

    gradcam = GradCAM(model, target_layer)

    x, display_img = load_image_for_model(image_path)

    # Tahmin
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)
        pred_class = probs_to_class(probs)[0].item()

    # Ordinal yapı için her threshold ayrı ayrı CAM üretelim
    cams = []
    for target_idx in range(NUM_CLASSES - 1):
        cam, _ = gradcam.generate(x, target_idx)
        cams.append(cam)

    # Tahmin edilen sınıfa uygun birleşik CAM mantığı
    # pred_class = 0 ise yalnızca threshold-0'a odaklı,
    # pred_class > 0 ise ilk pred_class kadar threshold'ların ortalaması
    if pred_class == 0:
        final_cam = cams[0]
    else:
        final_cam = np.mean(cams[:pred_class], axis=0)

    overlay, raw_heatmap = overlay_heatmap_on_image(display_img, final_cam)
    overlay = draw_text(overlay, f'Predicted KL: {pred_class}')

    stem = image_path.stem
    out_overlay = OUTPUT_DIR / f'{stem}_gradcam_overlay.jpg'
    out_heatmap = OUTPUT_DIR / f'{stem}_gradcam_heatmap.jpg'
    out_input = OUTPUT_DIR / f'{stem}_input.jpg'

    cv2.imwrite(str(out_overlay), overlay)
    cv2.imwrite(str(out_heatmap), raw_heatmap)
    cv2.imwrite(str(out_input), cv2.cvtColor(display_img, cv2.COLOR_RGB2BGR))

    print('✅ Predicted KL class:', pred_class)
    print('✅ Saved input:', out_input)
    print('✅ Saved heatmap:', out_heatmap)
    print('✅ Saved overlay:', out_overlay)


if __name__ == '__main__':
    main()