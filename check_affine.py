import nibabel as nib
import numpy as np

img = nib.load(r'D:\nnUNet\refinement_project\dataset_v2\images\case_0025.nii.gz')
lbl = nib.load(r'D:\nnUNet\refinement_project\dataset_v2\labels\case_0025.nii.gz')

print('=== IMAGE ===')
print('Shape:  ', img.shape)
print('Zooms:  ', img.header.get_zooms())
print('Affine:\n', np.round(img.affine, 2))

print()
print('=== LABEL ===')
print('Shape:  ', lbl.shape)
print('Zooms:  ', lbl.header.get_zooms())
print('Affine:\n', np.round(lbl.affine, 2))

print()
print('Affines match:', np.allclose(img.affine, lbl.affine, atol=0.1))
print('Shapes match: ', img.shape == lbl.shape)
print('Label voxels =1:', int((np.array(lbl.dataobj) > 0.5).sum()))