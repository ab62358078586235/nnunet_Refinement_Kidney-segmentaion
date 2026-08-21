# ensemble_predict.py
# Runs all 5 fold models and averages predictions
# Best approach for external cases without GT

import os
import sys
import numpy as np
import nibabel as nib
import torch

BASE_DIR  = r"D:\nnUNet\refinement_project"
RUNS_DIR  = os.path.join(BASE_DIR, "runs_v3")
IMAGE_DIR = os.path.join(BASE_DIR, "dataset_v2", "images")
PRED_DIR  = r"D:\nnUNet\predict_output_v2"
OUT_DIR   = os.path.join(BASE_DIR, "ensemble_output")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

from models.attention_unet import AttentionUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_ensemble(case_name: str):
    print(f"\nEnsemble prediction for: {case_name}")
    print("="*50)

    # Load image and nnunet prediction
    img_nib  = nib.load(os.path.join(IMAGE_DIR, f"{case_name}.nii.gz"))
    pred_nib = nib.load(os.path.join(PRED_DIR,  f"{case_name}.nii.gz"))

    img_data  = np.asarray(img_nib.dataobj).astype(np.float32)
    pred_data = np.asarray(pred_nib.dataobj).astype(np.float32)

    # Normalize
    vmin, vmax = img_data.min(), img_data.max()
    img_data   = (img_data - vmin) / (vmax - vmin + 1e-6)
    pred_data  = (pred_data > 0.5).astype(np.float32)

    H, W, D = img_data.shape
    all_probs = np.zeros((5, H, W, D), dtype=np.float32)

    # Run each fold model
    for fold_idx in range(5):
        model_path = os.path.join(RUNS_DIR, f"fold_{fold_idx}",
                                  "best_model.pth")
        if not os.path.isfile(model_path):
            print(f"  Fold {fold_idx}: model not found, skipping")
            continue

        model = AttentionUNet(in_channels=2, base_features=32)
        state = torch.load(model_path, map_location=DEVICE)
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)
        model.to(DEVICE)
        model.eval()

        fold_probs = np.zeros((H, W, D), dtype=np.float32)
        with torch.no_grad():
            for s in range(D):
                inp = np.stack([img_data[:,:,s],
                               pred_data[:,:,s]], axis=0)[None]
                t   = torch.from_numpy(inp).float().to(DEVICE)
                out = model(t)
                prob = torch.sigmoid(out).squeeze().cpu().numpy()
                fold_probs[:,:,s] = prob

        all_probs[fold_idx] = fold_probs
        print(f"  Fold {fold_idx}: done ✅")

    # Average all fold probabilities
    ensemble_prob   = all_probs.mean(axis=0)
    ensemble_binary = (ensemble_prob > 0.5).astype(np.uint8)

    # Save
    out_path = os.path.join(OUT_DIR, f"{case_name}_ensemble.nii.gz")
    out_nib  = nib.Nifti1Image(ensemble_binary,
                                img_nib.affine,
                                img_nib.header)
    nib.save(out_nib, out_path)

    print(f"\n✅ Ensemble saved: {out_path}")
    print(f"   Kidney voxels: {ensemble_binary.sum()}")

    # Also copy to predict refined folder for tool
    copy_path = os.path.join(BASE_DIR, "dataset_v2",
                             "labels_fixed", f"{case_name}_ensemble.nii.gz")

    return out_path, ensemble_binary

if __name__ == "__main__":
    case = "case_0101"
    run_ensemble(case)