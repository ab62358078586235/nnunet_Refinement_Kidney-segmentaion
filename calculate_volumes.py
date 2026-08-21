# calculate_volumes.py
import os
import numpy as np
import nibabel as nib
import glob

BASE_DIR     = r"D:\nnUNet\refinement_project"
IMAGE_DIR    = os.path.join(BASE_DIR, "dataset_v2", "images")
PRED_DIR     = r"D:\nnUNet\predict_output_v2"
REFINED_DIR  = os.path.join(BASE_DIR, "refined_output_v3")
INTERACT_DIR = os.path.join(BASE_DIR, "interactive_output")

# External cases
external_cases = [
    "case_0101", "case_0102", "case_0103",
    "case_0104", "case_0105", "case_0106"
]

def get_volume_ml(mask_path, img_path):
    img_nib = nib.load(img_path)
    zooms   = img_nib.header.get_zooms()[:3]
    vox_ml  = (float(zooms[0]) *
               float(zooms[1]) *
               float(zooms[2])) / 1000.0
    mask    = (np.asarray(
        nib.load(mask_path).dataobj) > 0.5)
    return mask.sum() * vox_ml

print("="*65)
print("EXTERNAL CASES — VOLUME MEASUREMENTS")
print("="*65)
print(f"{'Case':<12} {'Slices':>7} {'nnUNet(mL)':>12} "
      f"{'Refined(mL)':>12} {'Interact(mL)':>13} "
      f"{'Status':>10}")
print("-"*65)

results = []
for name in external_cases:
    img_p  = os.path.join(IMAGE_DIR, f"{name}.nii.gz")
    pred_p = os.path.join(PRED_DIR,  f"{name}.nii.gz")

    # Find refined file
    ref_p  = os.path.join(REFINED_DIR, f"{name}.nii.gz")

    # Find interactive file
    int_files = glob.glob(
        os.path.join(INTERACT_DIR,
                     f"{name}*.nii.gz"))
    int_p = int_files[0] if int_files else None

    if not os.path.isfile(img_p):
        print(f"{name:<12} Image not found")
        continue

    img_nib  = nib.load(img_p)
    n_slices = img_nib.shape[2]

    vol_nn  = get_volume_ml(pred_p, img_p) \
              if os.path.isfile(pred_p) else 0
    vol_ref = get_volume_ml(ref_p, img_p) \
              if os.path.isfile(ref_p) else 0
    vol_int = get_volume_ml(int_p, img_p) \
              if int_p else 0

    # Clinical range check
    # Normal both kidneys: 220-380 mL
    if 150 < vol_int < 500:
        status = "Normal ✅"
    elif vol_int < 150:
        status = "Low ⚠️"
    else:
        status = "High ⚠️"

    print(f"{name:<12} {n_slices:>7} "
          f"{vol_nn:>12.1f} "
          f"{vol_ref:>12.1f} "
          f"{vol_int:>13.1f} "
          f"{status:>10}")

    results.append({
        'case': name,
        'slices': n_slices,
        'vol_nn': vol_nn,
        'vol_ref': vol_ref,
        'vol_int': vol_int
    })

print("-"*65)
if results:
    print(f"{'Mean':<12} "
          f"{'':>7} "
          f"{np.mean([r['vol_nn']  for r in results]):>12.1f} "
          f"{np.mean([r['vol_ref'] for r in results]):>12.1f} "
          f"{np.mean([r['vol_int'] for r in results]):>13.1f}")

print(f"\nNormal kidney volume reference:")
print(f"  Single kidney: 110-190 mL")
print(f"  Both kidneys:  220-380 mL")
print(f"\n✅ Done!")