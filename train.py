import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim

# 🔷 Dice Loss (OUTSIDE class)
def dice_loss(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)

    pred = pred.reshape(-1)
    target = target.reshape(-1)

    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

    return 1 - dice

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1)   # ❗ NO sigmoid here
        )

    def forward(self, x):
        return self.conv(x)

def load_case(img_path, pred_path, gt_path):
    img = nib.load(img_path).get_fdata()
    pred = nib.load(pred_path).get_fdata()
    gt = nib.load(gt_path).get_fdata()

    img = (img - np.mean(img)) / (np.std(img) + 1e-8)

    return img, pred, gt

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model = SimpleNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 🔷 NEW LOSS
bce_loss = nn.BCEWithLogitsLoss()

data_dir = "D:/nnUNet/refinement_project/dataset"

cases = sorted(os.listdir(os.path.join(data_dir, "images")))
train_cases = cases[:7]

for epoch in range(10):
    total_loss = 0

    for case in train_cases:

        img_path = os.path.join(data_dir, "images", case)
        pred_path = os.path.join(data_dir, "preds", case)
        gt_path = os.path.join(data_dir, "labels", case)

        img, pred, gt = load_case(img_path, pred_path, gt_path)

        for z in range(img.shape[2]):

            input_slice = np.stack([img[:, :, z], pred[:, :, z]], axis=0)
            gt_slice = gt[:, :, z]

            input_tensor = torch.tensor(input_slice).unsqueeze(0).float().to(device)
            gt_tensor = torch.tensor(gt_slice).unsqueeze(0).unsqueeze(0).float().to(device)

            output = model(input_tensor)

            # 🔷 FINAL LOSS
            loss = bce_loss(output, gt_tensor) + dice_loss(output, gt_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "refinement_model.pth")
print("Training complete")