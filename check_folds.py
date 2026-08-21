from sklearn.model_selection import KFold
import glob, os

IMAGE_DIR = r'D:\nnUNet\refinement_project\dataset_v2\images'
PRED_DIR  = r'D:\nnUNet\predict_output_v2'
LABEL_DIR = r'D:\nnUNet\refinement_project\dataset_v2\labels_fixed'

all_images  = sorted(glob.glob(os.path.join(IMAGE_DIR, 'case_*.nii.gz')))
all_cases   = [os.path.basename(p).replace('.nii.gz','') for p in all_images]
valid_cases = [n for n in all_cases
               if os.path.isfile(os.path.join(PRED_DIR,  f'{n}.nii.gz')) and
                  os.path.isfile(os.path.join(LABEL_DIR, f'{n}.nii.gz'))]

print(f'Total valid cases: {len(valid_cases)}')
print()

kf = KFold(n_splits=5, shuffle=True, random_state=42)
for fold_idx, (tr_idx, vl_idx) in enumerate(kf.split(valid_cases)):
    val_cases = [valid_cases[i] for i in vl_idx]
    print(f'Fold {fold_idx}: VAL cases ({len(val_cases)}) = {val_cases}')
    print()