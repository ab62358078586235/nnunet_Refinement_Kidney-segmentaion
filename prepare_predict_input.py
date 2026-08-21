# prepare_predict_input.py
import os
import shutil

SOURCE = r"D:\nnUNet\refinement_project\dataset_v2\images"
DEST   = r"D:\nnUNet\predict_input_v2"
os.makedirs(DEST, exist_ok=True)

cases = sorted(os.listdir(SOURCE))
print("Copying " + str(len(cases)) + " cases...")

for case in cases:
    # nnUNet needs: casename_0000.nii.gz
    new_name = case.replace('.nii.gz', '_0000.nii.gz')
    src = os.path.join(SOURCE, case)
    dst = os.path.join(DEST,   new_name)
    shutil.copy2(src, dst)
    print("  " + new_name)

print("Done! " + str(len(cases)) + " files copied.")
print("Output: " + DEST)