# verify_fix.py
# Quick visual check that fixed labels align with images

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

IMAGE_DIR    = r"D:\nnUNet\refinement_project\dataset_v2\images"
LABEL_OLD    = r"D:\nnUNet\refinement_project\dataset_v2\labels"
LABEL_FIXED  = r"D:\nnUNet\refinement_project\dataset_v2\labels_fixed"

def check_case(case_name):
    img  = nib.load(f"{IMAGE_DIR}/{case_name}.nii.gz")
    old  = nib.load(f"{LABEL_OLD}/{case_name}.nii.gz")
    fix  = nib.load(f"{LABEL_FIXED}/{case_name}.nii.gz")

    img_data = np.asarray(img.dataobj).astype(np.float32)
    old_data = np.asarray(old.dataobj).astype(np.float32)
    fix_data = np.asarray(fix.dataobj).astype(np.float32)

    # Normalize image
    img_data = (img_data - img_data.min()) / (img_data.max() - img_data.min() + 1e-6)

    # Use middle slice
    mid = img_data.shape[2] // 2

    mri = np.rot90(img_data[:, :, mid], k=1)
    old_mask = np.rot90(old_data[:, :, mid], k=1)
    fix_mask = np.rot90(fix_data[:, :, mid], k=1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{case_name} — Middle Slice {mid}", fontsize=14)

    axes[0].imshow(mri, cmap='gray')
    axes[0].set_title("MRI only")
    axes[0].axis('off')

    axes[1].imshow(mri, cmap='gray')
    axes[1].contour(old_mask, levels=[0.5], colors='red',   linewidths=2)
    axes[1].set_title("OLD label (red) — should be wrong")
    axes[1].axis('off')

    axes[2].imshow(mri, cmap='gray')
    axes[2].contour(fix_mask, levels=[0.5], colors='lime',  linewidths=2)
    axes[2].set_title("FIXED label (green) — should match kidney")
    axes[2].axis('off')

    red_patch   = mpatches.Patch(color='red',  label='Old label')
    green_patch = mpatches.Patch(color='lime', label='Fixed label')
    fig.legend(handles=[red_patch, green_patch], loc='lower center', ncol=2)

    plt.tight_layout()
    out = f"D:\\nnUNet\\refinement_project\\results\\verify_{case_name}.png"
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")

    # Print stats
    print(f"\n{case_name}:")
    print(f"  Old label voxels:   {int(old_data.sum())}")
    print(f"  Fixed label voxels: {int(fix_data.sum())}")
    print(f"  Affines match now:  {np.allclose(img.affine, fix.affine, atol=0.1)}")

# Check these 3 key cases
for case in ["case_0025", "case_0096", "case_0010"]:
    check_case(case)

print("\nDone! Open results folder to see the comparison images.")