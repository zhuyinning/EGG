import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

import sys
# Add parent directory to path to find config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Paths
IMAGE_ROOT = config.IMAGE_DATA_PATH
MODEL_PATH = "./best_model_128ch.pth"
SAVE_DIR = "./explain_group_128ch"
os.makedirs(SAVE_DIR, exist_ok=True)

# Load model (ResNet50)
def load_model(device):
    print("Loading ResNet50 model ...")

    # Must match training model structure
    model = models.resnet50(weights=None)

    # Freeze layers (same as training)
    for name, param in model.named_parameters():
        if not name.startswith("layer4") and not name.startswith("fc"):
            param.requires_grad = False

    # Replace fc (same as training)
    num_ftrs = model.fc.in_features   # 2048
    model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_ftrs, 2)
)

    # Load trained weights
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model
    
# Preprocess images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def load_img(path):
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)

# Grad-CAM (Layer = layer4)
class GradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None

        layer = model.layer4[-1]
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        loss = output[0, class_idx]
        loss.backward()

        grads = self.gradients
        acts = self.activations

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1).squeeze().detach().cpu().numpy()

        cam = np.maximum(cam, 0)   # ReLU
        return cam

# Utility: Normalize + Smooth + Upsample
def process_cam(cam, upscale_size=(224, 224)):
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    cam = gaussian_filter(cam, sigma=1.0)

    cam_torch = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
    cam_up = F.interpolate(cam_torch, size=upscale_size, mode='bilinear', align_corners=False)
    cam_up = cam_up.squeeze().numpy()

    return cam_up
    
# Main: Group CAM
def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Device:", device)

    model = load_model(device)
    cam_gen = GradCAM(model)

    HC_cams = []
    MDD_cams = []
    subjects = sorted([d for d in os.listdir(IMAGE_ROOT) if os.path.isdir(os.path.join(IMAGE_ROOT, d))])
    
    print(f"Found {len(subjects)} subjects.")

    for sid in subjects:
        folder = os.path.join(IMAGE_ROOT, sid)
        
        # Limit to 10 images per subject for speed
        images = sorted([f for f in os.listdir(folder) if f.endswith(".png")])[:10]
        
        if not images:
            continue
            
        print(f"Processing {sid} ({len(images)} images)...")

        for img_name in images:
            img_path = os.path.join(folder, img_name)
            img_tensor = load_img(img_path).to(device)

            pred = model(img_tensor).argmax().item()

            cam = cam_gen.generate(img_tensor, pred)
            cam = process_cam(cam)

            if pred == 0:  # HC
                HC_cams.append(cam)
            else:
                MDD_cams.append(cam)

    HC_mean = np.mean(HC_cams, axis=0)
    MDD_mean = np.mean(MDD_cams, axis=0)
    diff = MDD_mean - HC_mean

    # Save images
    def save_heatmap(data, title, cmap="plasma"):
        plt.figure(figsize=(6, 6))
        plt.imshow(data, cmap=cmap)
        plt.colorbar()
        plt.title(title)
        plt.axis("off")
        plt.savefig(os.path.join(SAVE_DIR, title + ".png"), dpi=300, bbox_inches="tight")
        plt.close()

    save_heatmap(HC_mean, "HC_mean_CAM", cmap="plasma")
    save_heatmap(MDD_mean, "MDD_mean_CAM", cmap="plasma")
    save_heatmap(diff, "Diff_CAM_MDD_minus_HC", cmap="bwr")

    print("DONE. Saved in", SAVE_DIR)


if __name__ == "__main__":
    main()

