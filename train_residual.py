import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim

# 🔷 Dice Loss
def dice_loss(pred, target, smooth=1e-6):
    pred_sigmoid = torch.sigmoid(pred)

    pred_flat = pred_sigmoid.reshape(-1)
    target_flat = target.reshape(-1)

    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

    return 1 - dice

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

# 🔷 Loss for sigmoid outputs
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
            pred_slice = pred[:, :, z]
            gt_slice = gt[:, :, z]

            # 🔷 COMPUTE RESIDUAL: what correction is needed from pred to reach gt
            # This is the TARGET we want the model to predict
            residual_target = gt_slice.astype(np.float32) - pred_slice.astype(np.float32)

            input_tensor = torch.tensor(input_slice).unsqueeze(0).float().to(device)
            residual_tensor = torch.tensor(residual_target).unsqueeze(0).unsqueeze(0).float().to(device)

            output = model(input_tensor)

            # 🔷 Train model to predict the residual that brings pred closer to gt
            # Use BCE with logits loss (will apply sigmoid internally)
            loss = bce_loss(output, torch.sigmoid(residual_tensor)) + dice_loss(output, torch.sigmoid(residual_tensor))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "refinement_model_residual.pth")
print("Training complete")
