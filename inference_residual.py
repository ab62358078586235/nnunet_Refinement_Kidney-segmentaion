import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn

# 🔷 MODEL (outputs residual corrections, not full logits)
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
model.load_state_dict(torch.load("refinement_model_residual.pth", map_location=device))
model.eval()

data_dir = "D:/nnUNet/refinement_project/dataset"
output_dir = "D:/nnUNet/refinement_project/refined_output_residual"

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

    refined = np.zeros_like(pred, dtype=np.float32)

    for z in range(img.shape[2]):

        input_slice = np.stack([img[:, :, z], pred[:, :, z]], axis=0)
        input_tensor = torch.tensor(input_slice).unsqueeze(0).float().to(device)

        with torch.no_grad():
            output = model(input_tensor)

        # 🔷 MODEL OUTPUTS RESIDUAL (small corrections)
        # Apply sigmoid to original prediction, then add the residual
        original_prob = torch.sigmoid(torch.tensor(pred[:, :, z]).unsqueeze(0).unsqueeze(0).float())
        correction = output.squeeze().cpu().numpy()  # Small values like -0.1 to 0.1
        
        # Add correction to original probability
        refined_prob = original_prob.squeeze().numpy() + correction
        refined_prob = np.clip(refined_prob, 0, 1)  # Clamp to [0, 1]
        
        refined[:, :, z] = (refined_prob > 0.5).astype(np.uint8)

    out_path = os.path.join(output_dir, case)

    nib.save(
        nib.Nifti1Image(refined.astype(np.uint8), img_nifti.affine),
        out_path
    )

    print(f"Saved refined: {case}")

print("\nInference complete")
