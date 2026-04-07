import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch.nn as nn
from torchvision import models, transforms


import sys
import os
# Add parent directory to path to find config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
IMAGE_ROOT = config.IMAGE_DATA_PATH
MODEL_PATH = "./best_model_128ch.pth"
SAVE_ROOT = "./explain/results_128ch"
os.makedirs(SAVE_ROOT, exist_ok=True)

# Load Model (ResNet50)
def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Device:", device)

    # ---- Must match your training model ----
    model = models.resnet50(weights=None)

    # Freeze earlier layers (same strategy as training)
    for name, param in model.named_parameters():
        if not name.startswith("layer4") and not name.startswith("fc"):
            param.requires_grad = False

    # Replace FC layer (same as training)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_ftrs, 2)
)

    # Load checkpoint
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model, device

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Grad-CAM —— FIXED VERSION
class GradCAM:
    def __init__(self, model, target_layer="layer4"):
        self.model = model
        self.device = next(model.parameters()).device
        self.grad = None
        self.act = None

        layer = getattr(model, target_layer)

        layer.register_forward_hook(self.forward_hook)
        layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, inp, out):
        self.act = out.detach()            # shape (B, C, H, W)

    def backward_hook(self, module, grad_in, grad_out):
        self.grad = grad_out[0].detach()   # shape (B, C, H, W)

    def generate(self, img_tensor):
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        out = self.model(img_tensor)
        pred = out.argmax(dim=1).item()

        self.model.zero_grad()
        out[0, pred].backward()

        # ---- FIXED: channel-wise average to 2D (H,W) ----
        weights = self.grad.mean(dim=[0, 2, 3])        # shape (C,)
        cam = (weights[:, None, None] * self.act[0]).sum(0)  # shape (H, W)

        cam = torch.relu(cam)
        cam = cam / (cam.max() + 1e-8)
        cam = cam.cpu().numpy()

        return cam, pred

# Save overlay
def save_cam_overlay(pil_img, cam, save_path):
    cam_resized = np.array(Image.fromarray(cam).resize(pil_img.size, Image.BILINEAR))

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(pil_img)
    ax.imshow(cam_resized, cmap="jet", alpha=0.4)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()
    
# Main
def run():
    model, device = load_model()
    cam_gen = GradCAM(model)

    subjects = sorted([
        d for d in os.listdir(IMAGE_ROOT)
        if os.path.isdir(os.path.join(IMAGE_ROOT, d))
    ])

    count = 0
    for sid in subjects:
        if count >= 5: break
        count += 1
        subject_dir = os.path.join(IMAGE_ROOT, sid)
        print(f"\nProcessing subject {sid} ...")

        images = sorted([f for f in os.listdir(subject_dir) if f.endswith(".png")])
        if not images:
            print("  (empty)")
            continue

        best_score = -999
        best_img = None
        best_cam = None
        best_pred = None

        for fname in images:
            img_path = os.path.join(subject_dir, fname)
            pil_img = Image.open(img_path).convert("RGB")
            tensor = transform(pil_img)

            logits = model(tensor.unsqueeze(0).to(device))
            score = logits.max().item()

            if score > best_score:
                cam, pred = cam_gen.generate(tensor)
                best_score = score
                best_img = pil_img
                best_cam = cam
                best_pred = pred

        # ---- Save for this subject ----
        out_dir = os.path.join(SAVE_ROOT, sid)
        os.makedirs(out_dir, exist_ok=True)
        save_cam_overlay(best_img, best_cam, os.path.join(out_dir, f"best_subject_cam_pred{best_pred}.png"))

        print(f"  ✔ Saved: {sid}/best_subject_cam_pred{best_pred}.png")


if __name__ == "__main__":
    run()
