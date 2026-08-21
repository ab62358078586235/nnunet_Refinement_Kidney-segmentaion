# =============================================================================
# run_pipeline.py
# AUTOMATED KIDNEY SEGMENTATION PIPELINE
#
# Usage:
#   conda activate refine_model
#   python run_pipeline.py
#
# Or with arguments:
#   python run_pipeline.py --dicom "D:\cases\patient1" --case case_0102
# =============================================================================
import os
import sys
import glob
import shutil
import argparse
import subprocess
import numpy as np
import nibabel as nib
import torch

# ---- Paths ------------------------------------------------------------------
BASE_DIR   = r"D:\nnUNet\refinement_project"
IMAGE_DIR  = os.path.join(BASE_DIR, "dataset_v2", "images")
PRED_DIR   = r"D:\nnUNet\predict_output_v2"
RUNS_DIR   = os.path.join(BASE_DIR, "runs_v3")
NEW_CASES  = os.path.join(BASE_DIR, "new_cases")
DCM2NIIX   = r"C:\Users\ry323\Downloads\dcm2niix_win\dcm2niix.exe"
NNUNET_EXE = r"C:\Users\ry323\AppData\Local\conda\conda\envs\kidney_seg\Scripts\nnUNetv2_predict.exe"
NNUNET_ENV = r"C:\Users\ry323\AppData\Local\conda\conda\envs\kidney_seg"
sys.path.insert(0, BASE_DIR)

# =============================================================================
# STEP 1 — DICOM CONVERSION
# =============================================================================
def step1_convert_dicom(dicom_folder: str, case_name: str) -> str:
    print(f"\n{'='*55}")
    print(f"  STEP 1/3 — DICOM Conversion")
    print(f"{'='*55}")
    print(f"  Input:  {dicom_folder}")
    out_path = os.path.join(IMAGE_DIR, f"{case_name}.nii.gz")
    if os.path.isfile(out_path):
        print(f"  [SKIP] Already exists: {out_path}")
        return out_path
    os.makedirs(NEW_CASES, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    cmd = [DCM2NIIX, "-z", "y", "-f", case_name,
           "-o", NEW_CASES, dicom_folder]
    print(f"  Running dcm2niix...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    candidates = glob.glob(
        os.path.join(NEW_CASES, f"{case_name}*.nii.gz"))
    if not candidates:
        print(f"  ❌ Conversion failed!")
        print(f"  Error: {result.stderr}")
        return None
    shutil.copy(candidates[0], out_path)
    print(f"  ✅ Converted: {out_path}")
    img = nib.load(out_path)
    print(f"  Shape: {img.shape}")
    if img.shape[2] != 17:
        print(f"  ⚠️  Warning: expected 17 slices,"
              f" got {img.shape[2]}")
    return out_path

# =============================================================================
# STEP 2 — nnUNet PREDICTION
# =============================================================================
def step2_nnunet(case_name: str) -> str:
    print(f"\n{'='*55}")
    print(f"  STEP 2/3 — nnUNet Prediction")
    print(f"{'='*55}")
    pred_path = os.path.join(PRED_DIR, f"{case_name}.nii.gz")
    if os.path.isfile(pred_path):
        print(f"  [SKIP] Already exists: {pred_path}")
        return pred_path
    input_dir  = os.path.join(NEW_CASES, "nnunet_input")
    output_dir = os.path.join(NEW_CASES, "nnunet_output")
    os.makedirs(input_dir,  exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(PRED_DIR,   exist_ok=True)
    src = os.path.join(IMAGE_DIR, f"{case_name}.nii.gz")
    dst = os.path.join(input_dir, f"{case_name}_0000.nii.gz")
    shutil.copy(src, dst)
    print(f"  Input prepared: {dst}")
    print(f"  Running nnUNet (~1-2 minutes)...")
    nnunet_env = os.environ.copy()
    nnunet_env["PATH"] = (
        NNUNET_ENV + r"\Scripts;" +
        NNUNET_ENV + r"\Library\bin;" +
        nnunet_env.get("PATH", "")
    )
    nnunet_env["PYTHONPATH"] = ""
    cmd = [
        NNUNET_EXE,
        "-d", "1",
        "-i", input_dir,
        "-o", output_dir,
        "-c", "3d_fullres",
        "-f", "all",
        "-chk", "checkpoint_best.pth"
    ]
    subprocess.run(cmd, env=nnunet_env)
    pred_temp = os.path.join(
        output_dir, f"{case_name}.nii.gz")
    if not os.path.isfile(pred_temp):
        print(f"\n  ⚠️  Auto prediction failed.")
        print(f"  Please run manually in a new terminal:")
        print(f"  ─────────────────────────────────────")
        print(f"  conda activate kidney_seg")
        print(f"  nnUNetv2_predict -d 1 \\")
        print(f"    -i \"{input_dir}\" \\")
        print(f"    -o \"{output_dir}\" \\")
        print(f"    -c 3d_fullres -f all \\")
        print(f"    -chk checkpoint_best.pth")
        print(f"  ─────────────────────────────────────")
        input("\n  Press Enter after running manually...")
        if not os.path.isfile(pred_temp):
            print("  ❌ Still not found. Skipping.")
            return None
    shutil.copy(pred_temp, pred_path)
    print(f"  ✅ Prediction saved: {pred_path}")
    if os.path.isfile(dst):
        os.remove(dst)
    return pred_path

# =============================================================================
# STEP 3 — ML REFINEMENT
# =============================================================================
def step3_refine(case_name: str,
                 img_path: str,
                 pred_path: str) -> str:
    print(f"\n{'='*55}")
    print(f"  STEP 3/3 — ML Refinement")
    print(f"{'='*55}")
    refined_dir  = os.path.join(BASE_DIR, "refined_output_v3")
    refined_path = os.path.join(
        refined_dir, f"{case_name}.nii.gz")

    if os.path.isfile(refined_path):
        print(f"  [SKIP] Already exists: {refined_path}")
        return refined_path

    try:
        from models.attention_unet import AttentionUNet
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"  Device: {device}")
        fold_scores = {
            0:0.8162, 1:0.8523, 2:0.8245,
            3:0.8232, 4:0.8494}
        best_fold  = max(fold_scores,
                         key=fold_scores.get)
        model_path = os.path.join(
            RUNS_DIR, f"fold_{best_fold}",
            "best_model.pth")
        if not os.path.isfile(model_path):
            print(f"  ⚠️  Model not found: {model_path}")
            return pred_path
        print(f"  Model: fold_{best_fold}/best_model.pth")
        model = AttentionUNet(
            in_channels=2, base_features=32)
        state = torch.load(model_path,
                           map_location=device,
                           weights_only=False)
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()
        img_nib  = nib.load(img_path)
        pred_nib = nib.load(pred_path)
        img_d  = np.asarray(
            img_nib.dataobj).astype(np.float32)
        pred_d = np.asarray(
            pred_nib.dataobj).astype(np.float32)
        vmin, vmax = img_d.min(), img_d.max()
        img_d  = (img_d-vmin)/(vmax-vmin+1e-6)
        pred_d = (pred_d > 0.5).astype(np.float32)
        H, W, D = img_d.shape
        refined = np.zeros((H,W,D), dtype=np.float32)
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
        os.makedirs(refined_dir, exist_ok=True)
        out_nib = nib.Nifti1Image(
            binary, img_nib.affine, img_nib.header)
        nib.save(out_nib, refined_path)
        print(f"  ✅ Refined saved: {refined_path}")
        print(f"  Kidney voxels:  {binary.sum()}")
        return refined_path
    except Exception as e:
        print(f"  ⚠️  Refinement failed: {e}")
        return pred_path

# =============================================================================
# LAUNCH INTERACTIVE TOOL
# =============================================================================
def launch_tool(case_name: str,
                img_path: str,
                pred_path: str):
    print(f"\n{'='*55}")
    print(f"  Launching Interactive Tool")
    print(f"{'='*55}")
    print(f"  Case:  {case_name}")
    label_path = os.path.join(
        BASE_DIR, "dataset_v2",
        "labels_fixed", f"{case_name}.nii.gz")
    cmd = [sys.executable,
           os.path.join(BASE_DIR,
           "interactive_tool_v2.py"),
           "--image", img_path,
           "--pred",  pred_path]
    if os.path.isfile(label_path):
        cmd += ["--label", label_path]
        print(f"  GT label: found ✅")
    else:
        print(f"  GT label: not available")
    subprocess.run(cmd)

# =============================================================================
# PROCESS A SINGLE CASE
# =============================================================================
def process_case(case_name: str,
                 dicom_folder: str,
                 skip_nnunet: bool = False,
                 launch: bool = True):
    print(f"\n{'='*55}")
    print(f"  PROCESSING: {case_name}")
    print(f"{'='*55}")

    # Step 1 — DICOM conversion
    if dicom_folder and os.path.isdir(dicom_folder):
        img_path = step1_convert_dicom(
            dicom_folder, case_name)
    else:
        img_path = os.path.join(
            IMAGE_DIR, f"{case_name}.nii.gz")
        if not os.path.isfile(img_path):
            print(f"  ❌ Image not found: {img_path}")
            return False
        print(f"  [SKIP] Using existing: {img_path}")

    if img_path is None:
        print(f"  ❌ Skipping {case_name} — conversion failed")
        return False

    # Step 2 — nnUNet
    pred_path = os.path.join(
        PRED_DIR, f"{case_name}.nii.gz")
    if skip_nnunet and os.path.isfile(pred_path):
        print(f"\n  [SKIP] nnUNet prediction exists")
    else:
        pred_path = step2_nnunet(case_name)
        if pred_path is None:
            print(f"  ❌ Skipping {case_name} — nnUNet failed")
            return False

    # Step 3 — Refinement
    step3_refine(case_name, img_path, pred_path)

    # Launch tool
    if launch:
        launch_tool(case_name, img_path, pred_path)

    return True

# =============================================================================
# MAIN — SINGLE OR BATCH MODE
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Automated Kidney Segmentation Pipeline")
    parser.add_argument("--dicom", type=str, default=None)
    parser.add_argument("--case", type=str, default=None)
    parser.add_argument("--skip_nnunet",
                        action="store_true")
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f"  KIDNEY SEGMENTATION PIPELINE")
    print(f"{'='*55}")

    # ── Ask user: Single or Batch ──────────
    print(f"\n  How would you like to run?")
    print(f"  [1] Single case")
    print(f"  [2] Batch — multiple cases")
    choice = input("\n  Enter 1 or 2: ").strip()

    # ==========================================================
    # SINGLE CASE MODE
    # ==========================================================
    if choice == "1":
        print(f"\n  ── SINGLE CASE MODE ──")

        case_name = args.case
        if not case_name:
            case_name = input(
                "  Case name (e.g. case_0121): ").strip()
            if not case_name:
                case_name = "case_0121"

        dicom_folder = args.dicom
        if not dicom_folder:
            default = os.path.join(NEW_CASES, case_name)
            print(f"  DICOM folder [{default}]:")
            inp = input("  Path (Enter for default): ").strip()
            dicom_folder = inp.strip('"') if inp else default

        process_case(
            case_name,
            dicom_folder,
            skip_nnunet=args.skip_nnunet,
            launch=True)

    # ==========================================================
    # BATCH MODE
    # ==========================================================
    elif choice == "2":
        print(f"\n  ── BATCH MODE ──")
        print(f"  Available folders in new_cases\\:")
        print(f"  ─────────────────────────────────")

        # Show available folders
        available = sorted([
            d for d in os.listdir(NEW_CASES)
            if os.path.isdir(os.path.join(NEW_CASES, d))
            and d.startswith("case_")
        ])
        for i, c in enumerate(available):
            print(f"  {i+1:>3}. {c}")

        print(f"\n  Enter cases to process:")
        print(f"  Option A — Range:  0121-0124")
        print(f"  Option B — List:   0121,0122,0123")
        print(f"  Option C — All:    all")
        batch_input = input("\n  Your choice: ").strip()

        # Parse input
        cases_to_run = []

        if batch_input.lower() == "all":
            cases_to_run = available

        elif "-" in batch_input:
            # Range like 0121-0124
            parts = batch_input.split("-")
            try:
                start = int(parts[0])
                end   = int(parts[1])
                cases_to_run = [
                    f"case_{str(n).zfill(4)}"
                    for n in range(start, end+1)
                ]
            except:
                print("  ❌ Invalid range format")
                sys.exit(1)

        elif "," in batch_input:
            # List like 0121,0122,0123
            parts = batch_input.split(",")
            cases_to_run = [
                f"case_{p.strip().zfill(4)}"
                for p in parts
            ]

        else:
            # Single number entered in batch mode
            cases_to_run = [
                f"case_{batch_input.strip().zfill(4)}"]

        # Confirm before running
        print(f"\n  Cases to process ({len(cases_to_run)}):")
        for c in cases_to_run:
            dicom_path = os.path.join(NEW_CASES, c)
            exists = "✅" if os.path.isdir(dicom_path) \
                     else "❌ folder not found"
            print(f"    → {c}  {exists}")

        confirm = input(
            f"\n  Start batch? (y/n): ").strip().lower()
        if confirm != "y":
            print("  Cancelled.")
            sys.exit(0)

        # Ask if tool should open after each case
        print(f"\n  Open interactive tool after each case?")
        print(f"  [1] Yes — review each case one by one")
        print(f"  [2] No  — run all refinements silently")
        tool_choice = input("  Enter 1 or 2: ").strip()
        launch_tool_flag = (tool_choice == "1")

        # Run batch
        results = []
        for i, case_name in enumerate(cases_to_run):
            print(f"\n\n{'#'*55}")
            print(f"  CASE {i+1}/{len(cases_to_run)}: {case_name}")
            print(f"{'#'*55}")
            dicom_folder = os.path.join(NEW_CASES, case_name)
            success = process_case(
                case_name,
                dicom_folder,
                skip_nnunet=args.skip_nnunet,
                launch=launch_tool_flag)
            results.append((case_name, success))

        # Summary
        print(f"\n\n{'='*55}")
        print(f"  BATCH COMPLETE — SUMMARY")
        print(f"{'='*55}")
        for case_name, success in results:
            status = "✅ Done" if success else "❌ Failed"
            print(f"  {case_name}:  {status}")
        print(f"{'='*55}")

        # If tool was not opened — offer to open now
        if not launch_tool_flag:
            print(f"\n  Open interactive tool now for a case?")
            open_now = input(
                "  Case name (or Enter to skip): ").strip()
            if open_now:
                case_name = open_now \
                    if open_now.startswith("case_") \
                    else f"case_{open_now.zfill(4)}"
                img_path  = os.path.join(
                    IMAGE_DIR, f"{case_name}.nii.gz")
                pred_path = os.path.join(
                    PRED_DIR, f"{case_name}.nii.gz")
                if os.path.isfile(img_path) and \
                   os.path.isfile(pred_path):
                    launch_tool(case_name,
                                img_path, pred_path)
                else:
                    print(f"  ❌ Files not found for {case_name}")
    else:
        print("  ❌ Invalid choice. Enter 1 or 2.")
        sys.exit(1)

    print(f"\n{'='*55}")
    print(f"  PIPELINE COMPLETE ✅")
    print(f"{'='*55}")

if __name__ == "__main__":
    main()