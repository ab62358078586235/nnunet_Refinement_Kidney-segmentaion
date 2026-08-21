python -c "
import nibabel as nib
import shutil
import os

# Copy file with correct extension
src = r'D:\nnUNet\raw_data\507\v2a\507_v2a.gz'
dst = r'D:\nnUNet\raw_data\507\v2a\507_v2a.nii.gz'

shutil.copy2(src, dst)
print('Copied to:', dst)

# Now try loading
try:
    img = nib.load(dst)
    print('SUCCESS!')
    print('Shape:', img.shape)
    print('Dtype:', img.get_data_dtype())
except Exception as e:
    print('ERROR:', e)
"