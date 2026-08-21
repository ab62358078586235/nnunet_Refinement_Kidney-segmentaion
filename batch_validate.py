# batch_validate.py
# Run pipeline on multiple cases automatically
# Edit the CASES list below then run:
# python batch_validate.py

import os
import sys
import subprocess
import shutil

BASE_DIR   = r"D:\nnUNet\refinement_project"
NEW_CASES  = os.path.join(BASE_DIR, "new_cases")
IMAGE_DIR  = os.path.join(BASE_DIR, "dataset_v2", "images")
PRED_DIR   = r"D:\nnUNet\predict_output_v2"
DCM2NIIX   = r"C:\Users\ry323\Downloads\dcm2niix_win\dcm2niix.exe"
NNUNET_EXE = r"C:\Users\ry323\AppData\Local\conda\conda\envs\kidney_seg\Scripts\nnUNetv2_predict.exe"
NNUNET_ENV = r"C:\Users\ry323\AppData\Local\conda\conda\envs\kidney_seg"

sys.path.insert(0, BASE_DIR)

# ---- EDIT THIS LIST: add your case names ----
CASES = [
    "case_0104",
    "case_0105",
    "case_0106",
    "case_0107",
    "case_0108",
    "case_0109",
    "case_0110",
    "case_0111",
    "case_0112",
    "case_0113",
    "case_0114",
    "case_0115",
    "case_0116",
    "case_0117",
    "case_0118",
    "case_0119",
    "case_0120",
]
# ---------------------------------------------

import os as _os
nnunet_env = _os.environ.copy()
nnunet_env["PATH"] = (
    NNUNET_ENV + r"\Scripts;" +
    NNUNET_ENV + r"\Library\bin;" +
    nnunet_env.get("PATH", "")
)

success  = []
failed   = []
skipped  = []

print(f"\n{'='*55}")
print(f"  BATCH VALIDATION — {len(CASES)} cases")
print(f"{'='*55}\n")

for case_name in CASES:
    print(f"\n[{CASES.index(case_name)+1}/{len(CASES)}] {case_name}")
    print("-" * 40)

    dicom_folder = os.path.join(NEW_CASES, case_name)
    img_out      = os.path.join(IMAGE_DIR, f"{case_name}.nii.gz")
    pred_out     = os.path.join(PRED_DIR,  f"{case_name}.nii.gz")
    input_dir    = os.path.join(NEW_CASES, "nnunet_input")
    output_dir   = os.path.join(NEW_CASES, "nnunet_output")

    os.makedirs(input_dir,  exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Check DICOM folder exists
    if not os.path.isdir(dicom_folder):
        print(f"  ⚠️  DICOM folder not found: {dicom_folder}")
        skipped.append(case_name)
        continue

    # Step 1: Convert DICOM
    if os.path.isfile(img_out):
        print(f"  [SKIP] Image already exists")
    else:
        print(f"  Converting DICOM...")
        cmd = [DCM2NIIX, "-z", "y", "-f", case_name,
               "-o", NEW_CASES, dicom_folder]
        result = subprocess.run(cmd, capture_output=True, text=True)

        # Find and copy output
        import glob
        candidates = glob.glob(
            os.path.join(NEW_CASES, f"{case_name}*.nii.gz"))
        if candidates:
            shutil.copy(candidates[0], img_out)
            print(f"  ✅ Converted")
        else:
            print(f"  ❌ Conversion failed!")
            failed.append(case_name)
            continue

    # Step 2: nnUNet prediction
    if os.path.isfile(pred_out):
        print(f"  [SKIP] Prediction already exists")
    else:
        print(f"  Running nnUNet...")

        # Clear input folder
        for f in os.listdir(input_dir):
            os.remove(os.path.join(input_dir, f))

        # Copy with nnUNet format
        shutil.copy(img_out,
                    os.path.join(input_dir,
                                 f"{case_name}_0000.nii.gz"))

        cmd = [NNUNET_EXE, "-d", "1",
               "-i", input_dir,
               "-o", output_dir,
               "-c", "3d_fullres",
               "-f", "all",
               "-chk", "checkpoint_best.pth"]

        result = subprocess.run(
            cmd, capture_output=True,
            text=True, env=nnunet_env)

        pred_temp = os.path.join(
            output_dir, f"{case_name}.nii.gz")

        if os.path.isfile(pred_temp):
            shutil.copy(pred_temp, pred_out)
            print(f"  ✅ nnUNet predicted")
        else:
            print(f"  ❌ nnUNet failed!")
            failed.append(case_name)
            continue

    # Step 3: ML Refinement
    print(f"  Running ML refinement...")
    try:
        import numpy as np
        import nibabel as nib
        import torch
        from models.attention_unet import AttentionUNet

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        model_path = os.path.join(
            BASE_DIR, "runs_v3", "fold_1", "best_model.pth")
        model = AttentionUNet(in_channels=2, base_features=32)
        state = torch.load(model_path, map_location=device,
                          weights_only=False)
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()

        img_d  = np.asarray(
            nib.load(img_out).dataobj).astype(np.float32)
        pred_d = np.asarray(
            nib.load(pred_out).dataobj).astype(np.float32)

        vmin, vmax = img_d.min(), img_d.max()
        img_d  = (img_d-vmin)/(vmax-vmin+1e-6)
        pred_d = (pred_d > 0.5).astype(np.float32)

        H, W, D = img_d.shape
        refined = np.zeros((H, W, D), dtype=np.float32)

        with torch.no_grad():
            for s in range(D):
                inp = np.stack(
                    [img_d[:,:,s], pred_d[:,:,s]],
                    axis=0)[None]
                t   = torch.from_numpy(
                    inp).float().to(device)
                out = model(t)
                prob = torch.sigmoid(
                    out).squeeze().cpu().numpy()
                refined[:,:,s] = prob

        binary = (refined > 0.5).astype(np.uint8)

        refined_dir = os.path.join(
            BASE_DIR, "refined_output_v3")
        os.makedirs(refined_dir, exist_ok=True)
        ref_path = os.path.join(
            refined_dir, f"{case_name}.nii.gz")

        img_nib = nib.load(img_out)
        nib.save(nib.Nifti1Image(
            binary, img_nib.affine,
            img_nib.header), ref_path)

        print(f"  ✅ Refined: {binary.sum()} voxels")

        # Check if GT exists for Dice
        label_p = os.path.join(
            BASE_DIR, "dataset_v2",
            "labels_fixed", f"{case_name}.nii.gz")

        if os.path.isfile(label_p):
            gt = (np.asarray(
                nib.load(label_p).dataobj) > 0.5)
            nn_bin = pred_d > 0.5
            ref_bin = binary > 0.5
            def dice(p, g):
                p,g=p.astype(bool),g.astype(bool)
                i=(p&g).sum(); d=p.sum()+g.sum()
                return 2*i/d if d>0 else 1.0
            d_nn  = dice(nn_bin, gt)
            d_ref = dice(ref_bin, gt)
            print(f"  📊 Dice: nnUNet={d_nn:.4f} "
                  f"Refined={d_ref:.4f} "
                  f"({d_ref-d_nn:+.4f})")

        success.append(case_name)

    except Exception as e:
        print(f"  ❌ Refinement error: {e}")
        failed.append(case_name)

# Final summary
print(f"\n{'='*55}")
print(f"  BATCH COMPLETE")
print(f"{'='*55}")
print(f"  ✅ Success:  {len(success)}")
print(f"  ❌ Failed:   {len(failed)}")
print(f"  ⚠️  Skipped: {len(skipped)}")
if failed:
    print(f"\n  Failed cases:")
    for c in failed:
        print(f"    {c}")
if skipped:
    print(f"\n  Skipped (no DICOM folder):")
    for c in skipped:
        print(f"    {c}")
print(f"\n  Now open interactive_tool_v2.py")
print(f"  to review all cases visually!")