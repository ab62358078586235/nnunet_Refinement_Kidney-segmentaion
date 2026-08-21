# inference_v2.py
# Run refined segmentation on test cases
# ─────────────────────────────────────────────────────────────

import os
import numpy as np
import nibabel as nib
import torch

from models.attention_unet import AttentionUNet


def run_inference(model_path, data_dir, output_dir, cases, base_features=16):
    """
    Run inference on a list of cases.
    Saves refined segmentation as .nii.gz
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device       : {device}")

    # Load model
    model = AttentionUNet(
        in_channels   = 2,
        base_features = base_features
    ).to(device)

    model.load_state_dict(
        torch.load(model_path, map_location=device,weights_only=True)
    )
    model.eval()

    print(f"Model loaded : {model_path}")
    print(f"Output dir   : {output_dir}")
    print(f"Cases        : {len(cases)}")
    print("-" * 50)

    os.makedirs(output_dir, exist_ok=True)

    for case in cases:
        print(f"Processing   : {case}")

        # Load volumes
        img_nifti = nib.load(os.path.join(data_dir, "images", case))
        img       = img_nifti.get_fdata().astype(np.float32)
        pred      = nib.load(
                        os.path.join(data_dir, "preds", case)
                    ).get_fdata().astype(np.float32)

        # Normalize — same as training
        p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
        img     = np.clip(img, p1, p99)
        img     = (img - p1) / (p99 - p1 + 1e-8)

        # Run slice by slice
        refined = np.zeros_like(pred)

        with torch.no_grad():
            for z in range(img.shape[2]):
                inp   = np.stack([img[:, :, z], pred[:, :, z]], axis=0)
                inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)

                out  = model(inp_t)
                prob = torch.sigmoid(out)
                refined[:, :, z] = prob.squeeze().cpu().numpy()

        # Threshold at 0.5
        refined_bin = (refined > 0.5).astype(np.uint8)

        # Save with same header as original
        out_path = os.path.join(output_dir, case)
        nib.save(
            nib.Nifti1Image(
                refined_bin,
                img_nifti.affine,
                img_nifti.header
            ),
            out_path
        )
        print(f"  Saved      : {out_path}")

    print("-" * 50)
    print(f"Inference complete!")
    print(f"Output saved to: {output_dir}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    DATA_DIR   = "D:/nnUNet/refinement_project/dataset"
    OUTPUT_DIR = "D:/nnUNet/refinement_project/results/refined_v2"

    # Auto-find latest run
    RUNS_DIR = "D:/nnUNet/refinement_project/runs"
    all_runs = sorted(os.listdir(RUNS_DIR))
    latest   = os.path.join(RUNS_DIR, all_runs[-1], "best_model.pth")
    print(f"Using model  : {latest}")

    # Get test cases
    cases      = sorted(os.listdir(os.path.join(DATA_DIR, "images")))
    test_cases = cases[7:]

    print("=" * 50)
    print("INFERENCE v2")
    print("=" * 50)
    print(f"Test cases   : {test_cases}")
    print()

    run_inference(
        model_path    = latest,
        data_dir      = DATA_DIR,
        output_dir    = OUTPUT_DIR,
        cases         = test_cases,
        base_features = 16
    )