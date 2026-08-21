import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import nibabel as nib

print("VISUALIZE.PY STARTING...")

# PATHS
DATA_DIR    = "D:/nnUNet/refinement_project/dataset"
PRED_DIR    = "D:/nnUNet/refinement_project/dataset/preds"
REFINED_DIR = "D:/nnUNet/refinement_project/results/refined_v2"
OUTPUT_DIR  = "D:/nnUNet/refinement_project/results/visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Output dir  :", OUTPUT_DIR)

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def fix_orientation(data, src_affine, ref_affine):
    """
    Flip data axes to match reference orientation.
    GT is the reference — everything aligns to GT.
    """
    src = nib.aff2axcodes(src_affine)
    ref = nib.aff2axcodes(ref_affine)
    if src[0] != ref[0]:
        data = np.flip(data, axis=0).copy()
    if src[1] != ref[1]:
        data = np.flip(data, axis=1).copy()
    if src[2] != ref[2]:
        data = np.flip(data, axis=2).copy()
    return data

def load_gt(path):
    """Load GT mask — this is the reference, no flipping needed."""
    nii  = nib.load(path)
    data = nii.get_fdata().astype(np.float32)
    return data, nii.affine

def load_mask(path, gt_affine):
    """Load mask and align to GT orientation."""
    nii  = nib.load(path)
    data = nii.get_fdata().astype(np.float32)
    data = fix_orientation(data, nii.affine, gt_affine)
    return data

def normalize(path, gt_affine):
    """Load MRI, align to GT orientation, normalize."""
    nii  = nib.load(path)
    data = nii.get_fdata().astype(np.float32)
    data = fix_orientation(data, nii.affine, gt_affine)
    p1, p99 = np.percentile(data, 1), np.percentile(data, 99)
    data = np.clip(data, p1, p99)
    data = (data - p1) / (p99 - p1 + 1e-8)
    return data

def dice(pred, gt, smooth=1e-6):
    pred  = (pred > 0.5).astype(np.float32)
    gt    = (gt   > 0  ).astype(np.float32)
    inter = np.sum(pred * gt)
    return (2.0 * inter + smooth) / (np.sum(pred) + np.sum(gt) + smooth)

def best_z(gt_vol):
    counts = [np.sum(gt_vol[:,:,z] > 0) for z in range(gt_vol.shape[2])]
    return int(np.argmax(counts))

def top_z(gt_vol, n=4):
    counts = [np.sum(gt_vol[:,:,z] > 0) for z in range(gt_vol.shape[2])]
    idx = sorted(range(len(counts)),
                 key=lambda i: counts[i], reverse=True)[:n]
    return sorted(idx)

def draw_overlay(ax, mask, color):
    """Draw colored mask and contour on axis."""
    rgba = np.zeros((*mask.shape, 4))
    if   color == 'cyan':   rgba[:,:,0]=0;   rgba[:,:,1]=1;   rgba[:,:,2]=1
    elif color == 'orange': rgba[:,:,0]=1;   rgba[:,:,1]=0.5; rgba[:,:,2]=0
    elif color == 'lime':   rgba[:,:,0]=0;   rgba[:,:,1]=1;   rgba[:,:,2]=0
    rgba[:,:,3] = mask * 0.45
    ax.imshow(rgba, origin='upper')
    try:
        from skimage import measure
        if mask.sum() > 0:
            for c in measure.find_contours(mask, 0.5):
                ax.plot(c[:,1], c[:,0], color=color, linewidth=1.5)
    except Exception:
        pass

def load_all(case):
    """
    Load all volumes for one case.
    GT is reference — img, nn, ref all align to GT.
    """
    gt,  gt_aff = load_gt(os.path.join(DATA_DIR, "labels", case))
    img          = normalize(os.path.join(DATA_DIR, "images", case), gt_aff)
    nn           = load_mask(os.path.join(PRED_DIR,           case), gt_aff)
    ref          = load_mask(os.path.join(REFINED_DIR,        case), gt_aff)
    return img, nn, ref, gt

# GET TEST CASES
cases      = sorted(os.listdir(os.path.join(DATA_DIR, "images")))
test_cases = cases[7:]
print("Test cases  :", test_cases)
print()

# ─────────────────────────────────────────────────────────────
# FIGURE 1: 4-PANEL PER CASE
# ─────────────────────────────────────────────────────────────
print("="*55)
print("[1/4] 4-panel figures...")
print("="*55)

for case in test_cases:
    print("  " + case)
    try:
        img, nn, ref, gt = load_all(case)

        z     = best_z(gt)
        img_s = img[:,:,z].T
        nn_s  = nn [:,:,z].T
        ref_s = ref[:,:,z].T
        gt_s  = gt [:,:,z].T

        d_nn  = dice(nn_s,  gt_s)
        d_ref = dice(ref_s, gt_s)
        delta = d_ref - d_nn
        print("    z=" + str(z) +
              "  nnUNet=" + str(round(d_nn,4)) +
              "  Refined=" + str(round(d_ref,4)) +
              "  delta=" + str(round(delta,4)))

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.patch.set_facecolor('black')

        axes[0].imshow(img_s, cmap='gray', origin='upper')
        axes[0].set_title('MRI (T1w)', color='white',
                          fontsize=12, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(img_s, cmap='gray', origin='upper')
        draw_overlay(axes[1], (nn_s > 0.5).astype(float), 'cyan')
        axes[1].set_title('nnU-Net  Dice=' + str(round(d_nn,4)),
                          color='white', fontsize=12, fontweight='bold')
        axes[1].axis('off')

        axes[2].imshow(img_s, cmap='gray', origin='upper')
        draw_overlay(axes[2], (ref_s > 0.5).astype(float), 'orange')
        axes[2].set_title('Refined  Dice=' + str(round(d_ref,4)) +
                          '  delta=' + str(round(delta,4)),
                          color='white', fontsize=12, fontweight='bold')
        axes[2].axis('off')

        axes[3].imshow(img_s, cmap='gray', origin='upper')
        draw_overlay(axes[3], (gt_s > 0).astype(float), 'lime')
        axes[3].set_title('Ground Truth',
                          color='white', fontsize=12, fontweight='bold')
        axes[3].axis('off')

        patches = [
            mpatches.Patch(facecolor='cyan',   alpha=0.6, label='nnU-Net'),
            mpatches.Patch(facecolor='orange', alpha=0.6, label='Refined'),
            mpatches.Patch(facecolor='lime',   alpha=0.6, label='Ground Truth'),
        ]
        fig.legend(handles=patches, loc='lower center', ncol=3,
                   facecolor='black', labelcolor='white',
                   fontsize=11, bbox_to_anchor=(0.5, -0.02))

        cid = case.replace('.nii.gz', '')
        plt.suptitle('Kidney Segmentation  ' + cid + '  Slice ' + str(z),
                     color='white', fontsize=14,
                     fontweight='bold', y=1.02)
        plt.tight_layout()

        out = os.path.join(OUTPUT_DIR, cid + '_4panel.png')
        plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='black')
        plt.close()
        print("    SAVED: " + out)

    except Exception as e:
        print("    ERROR: " + str(e))
        import traceback; traceback.print_exc()

# ─────────────────────────────────────────────────────────────
# FIGURE 2: MULTI-SLICE
# ─────────────────────────────────────────────────────────────
print()
print("="*55)
print("[2/4] Multi-slice figures...")
print("="*55)

for case in test_cases:
    print("  " + case)
    try:
        img, nn, ref, gt = load_all(case)

        slices     = top_z(gt, n=4)
        col_titles = ['MRI (T1w)', 'nnU-Net', 'Refined', 'Ground Truth']
        colors     = [None, 'cyan', 'orange', 'lime']

        fig, axes = plt.subplots(4, 4, figsize=(20, 20))
        fig.patch.set_facecolor('black')

        for row, z in enumerate(slices):
            img_s = img[:,:,z].T
            nn_s  = nn [:,:,z].T
            ref_s = ref[:,:,z].T
            gt_s  = gt [:,:,z].T
            d_nn  = dice(nn_s, gt_s)
            d_ref = dice(ref_s, gt_s)
            vols  = [None, nn_s, ref_s, gt_s]

            for col, (vol, col_color) in enumerate(zip(vols, colors)):
                ax = axes[row, col]
                ax.imshow(img_s, cmap='gray', origin='upper')
                if vol is not None:
                    draw_overlay(ax, (vol > 0.5).astype(float), col_color)
                if row == 0:
                    ax.set_title(col_titles[col], color='white',
                                 fontsize=12, fontweight='bold')
                if col == 0:
                    ax.set_ylabel(
                        'z=' + str(z) +
                        '\nnn=' + str(round(d_nn,3)) +
                        '\nref=' + str(round(d_ref,3)),
                        color='white', fontsize=9,
                        rotation=0, labelpad=55, va='center'
                    )
                ax.axis('off')

        cid = case.replace('.nii.gz', '')
        plt.suptitle('Multi-Slice  ' + cid,
                     color='white', fontsize=14,
                     fontweight='bold', y=1.01)
        plt.tight_layout()

        out = os.path.join(OUTPUT_DIR, cid + '_multislice.png')
        plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='black')
        plt.close()
        print("    SAVED: " + out)

    except Exception as e:
        print("    ERROR: " + str(e))
        import traceback; traceback.print_exc()

# ─────────────────────────────────────────────────────────────
# FIGURE 3: DIFFERENCE MAPS
# ─────────────────────────────────────────────────────────────
print()
print("="*55)
print("[3/4] Difference maps...")
print("="*55)

for case in test_cases:
    print("  " + case)
    try:
        img, nn, ref, gt = load_all(case)

        z     = best_z(gt)
        img_s = img[:,:,z].T
        nn_s  = (nn [:,:,z] > 0.5).T.astype(np.uint8)
        ref_s = (ref[:,:,z] > 0.5).T.astype(np.uint8)
        gt_s  = (gt [:,:,z] > 0  ).T.astype(np.uint8)

        added   = (ref_s == 1) & (nn_s == 0)
        removed = (ref_s == 0) & (nn_s == 1)
        correct = (ref_s == 1) & (gt_s == 1)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.patch.set_facecolor('black')

        axes[0].imshow(img_s, cmap='gray', origin='upper')
        draw_overlay(axes[0], nn_s.astype(float), 'cyan')
        axes[0].set_title('nnU-Net  Dice=' + str(round(dice(nn_s,gt_s),4)),
                          color='white', fontsize=12, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(img_s, cmap='gray', origin='upper')
        diff = np.zeros((*img_s.shape, 4))
        diff[:,:,1] += added   * 1.0
        diff[:,:,3] += added   * 0.85
        diff[:,:,0] += removed * 1.0
        diff[:,:,3] += removed * 0.85
        diff[:,:,0] += correct * 0.9
        diff[:,:,1] += correct * 0.9
        diff[:,:,2] += correct * 0.9
        diff[:,:,3] += correct * 0.3
        diff = np.clip(diff, 0, 1)
        axes[1].imshow(diff, origin='upper')
        axes[1].set_title(
            'Changes  Added=' + str(added.sum()) +
            'px  Removed=' + str(removed.sum()) + 'px',
            color='white', fontsize=12, fontweight='bold')
        axes[1].axis('off')

        axes[2].imshow(img_s, cmap='gray', origin='upper')
        draw_overlay(axes[2], gt_s.astype(float), 'lime')
        axes[2].set_title(
            'Ground Truth  Dice(ref)=' + str(round(dice(ref_s,gt_s),4)),
            color='white', fontsize=12, fontweight='bold')
        axes[2].axis('off')

        patches = [
            mpatches.Patch(facecolor='lime',  alpha=0.8,
                           label='Added (' + str(added.sum()) + ' px)'),
            mpatches.Patch(facecolor='red',   alpha=0.8,
                           label='Removed (' + str(removed.sum()) + ' px)'),
            mpatches.Patch(facecolor='white', alpha=0.5,
                           label='Kept (TP)'),
        ]
        fig.legend(handles=patches, loc='lower center', ncol=3,
                   facecolor='black', labelcolor='white',
                   fontsize=11, bbox_to_anchor=(0.5, -0.04))

        cid = case.replace('.nii.gz', '')
        plt.suptitle('Difference Map  ' + cid + '  Slice ' + str(z),
                     color='white', fontsize=14,
                     fontweight='bold', y=1.02)
        plt.tight_layout()

        out = os.path.join(OUTPUT_DIR, cid + '_diffmap.png')
        plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='black')
        plt.close()
        print("    SAVED: " + out)

    except Exception as e:
        print("    ERROR: " + str(e))
        import traceback; traceback.print_exc()

# ─────────────────────────────────────────────────────────────
# FIGURE 4: ALL CASES OVERVIEW
# ─────────────────────────────────────────────────────────────
print()
print("="*55)
print("[4/4] All-cases overview...")
print("="*55)

try:
    col_titles = ['MRI (T1w)', 'nnU-Net', 'Refined', 'Ground Truth']
    colors     = [None, 'cyan', 'orange', 'lime']
    n_cases    = len(test_cases)

    fig, axes = plt.subplots(n_cases, 4, figsize=(20, 5*n_cases))
    fig.patch.set_facecolor('black')

    for row, case in enumerate(test_cases):
        print("  " + str(row+1) + "/" + str(n_cases) + ": " + case)

        img, nn, ref, gt = load_all(case)

        z     = best_z(gt)
        img_s = img[:,:,z].T
        nn_s  = nn [:,:,z].T
        ref_s = ref[:,:,z].T
        gt_s  = gt [:,:,z].T

        d_nn  = dice(nn_s, gt_s)
        d_ref = dice(ref_s, gt_s)
        delta = d_ref - d_nn
        vols  = [None, nn_s, ref_s, gt_s]

        for col, (vol, col_color) in enumerate(zip(vols, colors)):
            ax = axes[row, col]
            ax.imshow(img_s, cmap='gray', origin='upper')
            if vol is not None:
                draw_overlay(ax, (vol > 0.5).astype(float), col_color)
            if row == 0:
                ax.set_title(col_titles[col], color='white',
                             fontsize=13, fontweight='bold', pad=6)
            if col == 0:
                cid = case.replace('.nii.gz', '')
                ax.set_ylabel(
                    cid + '\nz=' + str(z) +
                    '\ndelta=' + str(round(delta,4)),
                    color='white', fontsize=9,
                    rotation=0, labelpad=65, va='center'
                )
            ax.axis('off')

    plt.suptitle(
        'All Test Cases  Kidney Segmentation\n'
        'MRI  |  nnU-Net  |  Refined  |  Ground Truth',
        color='white', fontsize=14, fontweight='bold', y=1.01
    )
    plt.tight_layout()

    out = os.path.join(OUTPUT_DIR, "all_cases_overview.png")
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()
    print("  SAVED: " + out)

except Exception as e:
    print("  ERROR: " + str(e))
    import traceback; traceback.print_exc()

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print()
print("="*55)
print("DONE! Files saved:")
print("="*55)
files = sorted(os.listdir(OUTPUT_DIR))
for f in files:
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print("  " + f + "  (" + str(round(size/1024)) + " KB)")