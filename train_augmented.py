import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim
import random
import cv2

# 🔷 Dice Loss
def dice_loss(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = pred.reshape(-1)
    target = target.reshape(-1)

    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

    return 1 - dice

# 🔷 Model
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1)
        )

    def forward(self, x):
        return self.conv(x)

# 🔷 Load data
def load_case(img_path, pred_path, gt_path):
    img = nib.load(img_path).get_fdata()
    pred = nib.load(pred_path).get_fdata()
    gt = nib.load(gt_path).get_fdata()

    img = (img - np.mean(img)) / (np.std(img) + 1e-8)

    return img, pred, gt

# 🔷 Augmentation
def augment(img_slice, pred_slice, gt_slice):

    if random.random() > 0.5:
        img_slice = np.fliplr(img_slice)
        pred_slice = np.fliplr(pred_slice)
        gt_slice = np.fliplr(gt_slice)

    angle = random.uniform(-10, 10)
    h, w = img_slice.shape
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)

    img_slice = cv2.warpAffine(img_slice, M, (w, h))
    pred_slice = cv2.warpAffine(pred_slice, M, (w, h))
    gt_slice = cv2.warpAffine(gt_slice, M, (w, h))

    return img_slice, pred_slice, gt_slice

# 🔷 Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model = SimpleNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
bce_loss = nn.BCEWithLogitsLoss()

data_dir = "D:/nnUNet/refinement_project/dataset"
cases = sorted(os.listdir(os.path.join(data_dir, "images")))
train_cases = cases[:7]

# 🔷 Training loop
for epoch in range(10):
    total_loss = 0

    for case in train_cases:

        img_path = os.path.join(data_dir, "images", case)
        pred_path = os.path.join(data_dir, "preds", case)
        gt_path = os.path.join(data_dir, "labels", case)

        img, pred, gt = load_case(img_path, pred_path, gt_path)

        for z in range(img.shape[2]):

            img_slice = img[:, :, z]
            pred_slice = pred[:, :, z]
            gt_slice = gt[:, :, z]

            # 🔥 AUGMENT
            img_slice, pred_slice, gt_slice = augment(img_slice, pred_slice, gt_slice)

            # 🔥 RESIDUAL TARGET
            residual = gt_slice - pred_slice

            input_slice = np.stack([img_slice, pred_slice], axis=0)

            input_tensor = torch.tensor(input_slice).unsqueeze(0).float().to(device)
            target_tensor = torch.tensor(residual).unsqueeze(0).unsqueeze(0).float().to(device)

            output = model(input_tensor)

            loss = bce_loss(output, target_tensor) + dice_loss(output, target_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# 🔥 SAVE NEW MODEL
torch.save(model.state_dict(), "refinement_model_residual.pth")
print("Training complete")