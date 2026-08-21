# setup_nnunet_v2_proper.py
import os
import shutil
import json

print("Setting up proper nnUNet dataset...")

SOURCE_IMAGES = r"D:\nnUNet\refinement_project\dataset_v2\images"
SOURCE_LABELS = r"D:\nnUNet\refinement_project\dataset_v2\labels"
NNUNET_RAW    = r"D:\nnUNet\nnUNet_raw\Dataset002_Kidney"

IMAGES_TR = os.path.join(NNUNET_RAW, "imagesTr")
LABELS_TR = os.path.join(NNUNET_RAW, "labelsTr")

# Clear existing
if os.path.exists(IMAGES_TR):
    shutil.rmtree(IMAGES_TR)
if os.path.exists(LABELS_TR):
    shutil.rmtree(LABELS_TR)

os.makedirs(IMAGES_TR, exist_ok=True)
os.makedirs(LABELS_TR, exist_ok=True)

cases = sorted(os.listdir(SOURCE_IMAGES))
print("Total cases: " + str(len(cases)))

# Use 80 for training 20 for test
train_cases = cases[:80]
test_cases  = cases[80:]

print("Train: " + str(len(train_cases)))
print("Test : " + str(len(test_cases)))

for case in train_cases:
    case_num = case.replace("case_","").replace(".nii.gz","")
    img_name = "KIDNEY_" + case_num + "_0000.nii.gz"
    lbl_name = "KIDNEY_" + case_num + ".nii.gz"

    shutil.copy2(
        os.path.join(SOURCE_IMAGES, case),
        os.path.join(IMAGES_TR, img_name)
    )
    shutil.copy2(
        os.path.join(SOURCE_LABELS, case),
        os.path.join(LABELS_TR, lbl_name)
    )

print("All training cases copied!")

# Save test cases for later
with open(r"D:\nnUNet\refinement_project\dataset_v2\test_cases_nnunet.json", 'w') as f:
    json.dump(test_cases, f, indent=2)

# Update dataset.json
dataset_json = {
    "channel_names": {"0": "T1"},
    "labels": {
        "background": 0,
        "kidney": 1
    },
    "numTraining": len(train_cases),
    "file_ending": ".nii.gz",
    "name": "Kidney_T1w_v2",
    "description": "T1w MRI Kidney Segmentation 80 training cases",
    "reference": "Master Thesis",
    "licence": "private",
    "release": "2.0"
}

with open(os.path.join(NNUNET_RAW, "dataset.json"), 'w') as f:
    json.dump(dataset_json, f, indent=2)

print("dataset.json updated!")
print()
print("=" * 50)
print("READY FOR TRAINING!")
print("=" * 50)
print("Training cases: " + str(len(train_cases)))
print("Test cases    : " + str(len(test_cases)))
print()
print("Test cases saved to:")
print("D:\\nnUNet\\refinement_project\\dataset_v2\\test_cases_nnunet.json")