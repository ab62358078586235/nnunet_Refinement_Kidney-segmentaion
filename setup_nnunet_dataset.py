# setup_nnunet_dataset.py
import os
import shutil
import json

print("Setting up nnUNet dataset structure...")

# ── PATHS ──────────────────────────────────────
SOURCE_IMAGES = r"D:\nnUNet\refinement_project\dataset_v2\images"
SOURCE_LABELS = r"D:\nnUNet\refinement_project\dataset_v2\labels"
NNUNET_RAW    = r"D:\nnUNet\nnUNet_raw\Dataset002_Kidney"
# ───────────────────────────────────────────────

IMAGES_TR = os.path.join(NNUNET_RAW, "imagesTr")
LABELS_TR = os.path.join(NNUNET_RAW, "labelsTr")

os.makedirs(IMAGES_TR, exist_ok=True)
os.makedirs(LABELS_TR, exist_ok=True)

print("Created folders:")
print("  " + IMAGES_TR)
print("  " + LABELS_TR)

# Get all cases
cases = sorted(os.listdir(SOURCE_IMAGES))
print("\nCopying " + str(len(cases)) + " cases...")

for case in cases:
    # Image: must be named KIDNEY_XXXX_0000.nii.gz
    case_num  = case.replace("case_", "").replace(".nii.gz", "")
    img_name  = "KIDNEY_" + case_num + "_0000.nii.gz"
    lbl_name  = "KIDNEY_" + case_num + ".nii.gz"

    src_img = os.path.join(SOURCE_IMAGES, case)
    src_lbl = os.path.join(SOURCE_LABELS, case)
    dst_img = os.path.join(IMAGES_TR,     img_name)
    dst_lbl = os.path.join(LABELS_TR,     lbl_name)

    shutil.copy2(src_img, dst_img)
    shutil.copy2(src_lbl, dst_lbl)

print("All cases copied!")

# Create dataset.json
dataset_json = {
    "channel_names": {
        "0": "T1"
    },
    "labels": {
        "background": 0,
        "kidney": 1
    },
    "numTraining": len(cases),
    "file_ending": ".nii.gz",
    "name": "Kidney_T1w_v2",
    "description": "T1w MRI Kidney Segmentation - 100 cases",
    "reference": "Master Thesis",
    "licence": "private",
    "release": "1.0"
}

json_path = os.path.join(NNUNET_RAW, "dataset.json")
with open(json_path, 'w') as f:
    json.dump(dataset_json, f, indent=2)

print("dataset.json created!")
print()
print("=" * 50)
print("nnUNet DATASET READY!")
print("=" * 50)
print("Location  : " + NNUNET_RAW)
print("Cases     : " + str(len(cases)))
print()
print("NEXT STEPS:")
print("1. Set environment variables")
print("2. Run: nnUNetv2_plan_and_preprocess -d 2 --verify_dataset_integrity")
print("3. Run: nnUNetv2_train 2 3d_fullres all")