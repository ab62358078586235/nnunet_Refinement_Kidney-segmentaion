# verify_data.py
import os
import nibabel as nib
import numpy as np

images_dir = r'D:\nnUNet\refinement_project\dataset_v2\images'
labels_dir = r'D:\nnUNet\refinement_project\dataset_v2\labels'

img_files = sorted(os.listdir(images_dir))
lbl_files = sorted(os.listdir(labels_dir))

print('Images:', len(img_files))
print('Labels:', len(lbl_files))
print()

for f in img_files[:3]:
    img = nib.load(os.path.join(images_dir, f)).get_fdata()
    lbl = nib.load(os.path.join(labels_dir, f)).get_fdata()
    print(f)
    print('  Image shape    :', img.shape)
    print('  Label shape    :', lbl.shape)
    print('  Label values   :', np.unique(lbl))
    print('  Kidney voxels  :', int(np.sum(lbl > 0)))
    print()

print('ALL GOOD!')