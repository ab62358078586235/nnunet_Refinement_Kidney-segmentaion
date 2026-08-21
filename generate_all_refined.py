import os
import sys
import numpy as np
import nibabel as nib
import torch

# ── PATHS ─────────────────────────────────────────────
BASE_DIR    = r"D:\nnUNet\refinement_project"
IMAGE_DIR   = os.path.join(BASE_DIR, "dataset_v2", "images")
NNUNET_DIR  = r"D:\nnUNet\predict_output_v2"
RUNS_DIR    = os.path.join(BASE_DIR, "runs_v3")
REFINED_DIR = os.path.join(BASE_DIR, "refined_output_v3")
os.makedirs(REFINED_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)

# ── MODEL SETUP ───────────────────────────────────────
from models.attention_unet import AttentionUNet

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Best fold = fold_1 (val dice 0.8523)
best_fold  = 4
model_path = os.path.join(
    RUNS_DIR, f"fold_{best_fold}", "best_model.pth")

print(f"Loading model: {model_path}")
model = AttentionUNet(in_channels=2, base_features=32)
state = torch.load(model_path,
                   map_location=device,
                   weights_only=False)
if "model_state_dict" in state:
    state = state["model_state_dict"]
model.load_state_dict(state, strict=False)
model.to(device)
model.eval()
print(f"✅ Model loaded\n")

# ── GET ALL CASES ─────────────────────────────────────
all_images = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.endswith(".nii.gz")
])
print(f"Found {len(all_images)} cases to process\n")
print("=" * 55)

# ── PROCESS EACH CASE ─────────────────────────────────
success = 0
skipped = 0
failed  = 0

for fname in all_images:
    case_name = fname.replace(".nii.gz", "")

    # Output path
    refined_path = os.path.join(
        REFINED_DIR, f"{case_name}.nii.gz")

    # Skip if already exists
    if os.path.isfile(refined_path):
        print(f"  [SKIP] {case_name} already exists")
        skipped += 1
        continue

    # Check nnUNet prediction exists
    pred_path = os.path.join(
        NNUNET_DIR, f"{case_name}.nii.gz")
    if not os.path.isfile(pred_path):
        print(f"  [SKIP] {case_name} — "
              f"no nnUNet prediction found")
        skipped += 1
        continue

    try:
        # Load image and prediction
        img_nib  = nib.load(os.path.join(
            IMAGE_DIR, f"{case_name}.nii.gz"))
        pred_nib = nib.load(pred_path)

        img_d  = np.asarray(
            img_nib.dataobj).astype(np.float32)
        pred_d = np.asarray(
            pred_nib.dataobj).astype(np.float32)

        # Normalise image
        vmin, vmax = img_d.min(), img_d.max()
        img_d  = (img_d - vmin) / (vmax - vmin + 1e-6)
        pred_d = (pred_d > 0.5).astype(np.float32)

        # Run refinement slice by slice
        H, W, D = img_d.shape
        refined = np.zeros(
            (H, W, D), dtype=np.float32)

        with torch.no_grad():
            for s in range(D):
                inp = np.stack(
                    [img_d[:,:,s],
                     pred_d[:,:,s]],
                    axis=0)[None]
                t   = torch.from_numpy(
                    inp).float().to(device)
                out = model(t)
                prob = torch.sigmoid(
                    out).squeeze().cpu().numpy()
                refined[:,:,s] = prob

        # Binarise
        binary = (refined > 0.5).astype(np.uint8)

        # Save
        out_nib = nib.Nifti1Image(
            binary,
            img_nib.affine,
            img_nib.header)
        nib.save(out_nib, refined_path)

        print(f"  ✅ {case_name} — "
              f"voxels: {binary.sum()}")
        success += 1

    except Exception as e:
        print(f"  ❌ {case_name} — Error: {e}")
        failed += 1

# ── SUMMARY ───────────────────────────────────────────
print("\n" + "=" * 55)
print(f"DONE!")
print(f"  ✅ Success:  {success}")
print(f"  ⏭️  Skipped: {skipped}")
print(f"  ❌ Failed:   {failed}")
print(f"  Total:      {success + skipped + failed}")
print(f"\nRefined predictions saved to:")
print(f"  {REFINED_DIR}")
print("=" * 55)