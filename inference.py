import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn

# 🔷 MODEL (NO sigmoid here)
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

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model = SimpleNet().to(device)
model.load_state_dict(torch.load("refinement_model.pth", map_location=device))
model.eval()

data_dir = "D:/nnUNet/refinement_project/dataset"
output_dir = "D:/nnUNet/refinement_project/refined_output"

os.makedirs(output_dir, exist_ok=True)

cases = sorted(os.listdir(os.path.join(data_dir, "images")))
test_cases = cases[7:]

print("Test cases:", test_cases)

for case in test_cases:

    img_path = os.path.join(data_dir, "images", case)
    pred_path = os.path.join(data_dir, "preds", case)

    img_nifti = nib.load(img_path)
    img = img_nifti.get_fdata()
    pred = nib.load(pred_path).get_fdata()

    img = (img - np.mean(img)) / (np.std(img) + 1e-8)

    refined = np.zeros_like(pred)

    for z in range(img.shape[2]):

        input_slice = np.stack([img[:, :, z], pred[:, :, z]], axis=0)
        input_tensor = torch.tensor(input_slice).unsqueeze(0).float().to(device)

        with torch.no_grad():
            output = model(input_tensor)

        # 🔷 APPLY sigmoid HERE (correct place)
        prob = torch.sigmoid(output)

        refined[:, :, z] = (prob.squeeze().cpu().numpy() > 0.5)

    out_path = os.path.join(output_dir, case)

    nib.save(
        nib.Nifti1Image(refined.astype(np.uint8), img_nifti.affine),
        out_path
    )

    print(f"Saved refined: {case}")

print("\nInference complete")