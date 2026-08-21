import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# ── CORRECT PATHS ─────────────────────────────────────
IMAGE_DIR   = r"D:\nnUNet\refinement_project\dataset_v2\images"
NNUNET_DIR  = r"D:\nnUNet\predict_output_v2"
REFINED_DIR = r"D:\nnUNet\refinement_project\refined_output_v3"
LABEL_DIR   = r"D:\nnUNet\refinement_project\dataset_v2\labels_fixed"
OUTPUT_DIR  = r"D:\nnUNet\refinement_project\results\thesis_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── CASES ─────────────────────────────────────────────
WORST_CASES = {
    "case_0049": {
        "dice_nn":  0.3119, "dice_ref": 0.3231,
        "hd_nn":  137.15,   "hd_ref":  34.32,
        "note": "Minimal Dice improvement — massive nnU-Net false positives",
        "slice": 7
    },
    "case_0070": {
        "dice_nn":  0.4995, "dice_ref": 0.8675,
        "hd_nn":   30.37,   "hd_ref":  34.84,
        "note": "Only case where HD95 worsened after refinement",
        "slice": 7
    }
}

TOP5_CASES = {
    "case_0047": {"dice_nn": 0.3718,
                  "dice_ref": 0.9251,
                  "delta": 0.553, "slice": None},
    "case_0025": {"dice_nn": 0.3685,
                  "dice_ref": 0.9142,
                  "delta": 0.546, "slice": None},
    "case_0060": {"dice_nn": 0.4088,
                  "dice_ref": 0.9116,
                  "delta": 0.503, "slice": None},
    "case_0018": {"dice_nn": 0.4193,
                  "dice_ref": 0.8841,
                  "delta": 0.465, "slice": None},
    "case_0017": {"dice_nn": 0.4199,
                  "dice_ref": 0.8768,
                  "delta": 0.457, "slice": None},
}
# ──────────────────────────────────────────────────────

def get_best_slice(mask1, mask2):
    """Return slice index with most combined mask pixels."""
    counts = [np.sum(mask1[:,:,s]) + np.sum(mask2[:,:,s])
              for s in range(mask1.shape[2])]
    return int(np.argmax(counts))

def load_case(case_id, fixed_slice=None):
    """Load image, nnunet, refined and GT for a case."""
    img = nib.load(os.path.join(IMAGE_DIR,
                  f"{case_id}.nii.gz")).get_fdata()
    nn  = nib.load(os.path.join(NNUNET_DIR,
                  f"{case_id}.nii.gz")).get_fdata()
    ref = nib.load(os.path.join(REFINED_DIR,
                  f"{case_id}.nii.gz")).get_fdata()

    # Binarise predictions
    nn  = (nn  > 0.5).astype(np.uint8)
    ref = (ref > 0.5).astype(np.uint8)

    # Try to load GT label
    gt_path = os.path.join(LABEL_DIR,
                           f"{case_id}.nii.gz")
    gt = None
    if os.path.exists(gt_path):
        gt_raw = nib.load(gt_path).get_fdata()
        gt = (gt_raw > 0.5).astype(np.uint8)

    # Use fixed slice or auto-pick best
    if fixed_slice is not None:
        s = fixed_slice
    else:
        s = get_best_slice(nn, ref)

    print(f"  {case_id}: using slice index {s} "
          f"(= slice {s+1} in tool)")

    # Extract and rotate slices
    img_s = np.rot90(img[:, :, s], k=1)
    nn_s  = np.rot90(nn [:, :, s], k=1)
    ref_s = np.rot90(ref[:, :, s], k=1)
    gt_s  = np.rot90(gt [:, :, s], k=1) \
            if gt is not None else None

    # Normalise image to [0, 1]
    img_s = (img_s - img_s.min()) / \
            (img_s.max() - img_s.min() + 1e-8)

    return img_s, nn_s, ref_s, gt_s


def overlay_mask(ax, img_s, mask_s,
                 color, alpha=0.45):
    """
    Overlay a filled semi-transparent mask
    on a grayscale MRI image (like the tool).
    color: 'green' or 'red'
    """
    ax.imshow(img_s, cmap='gray')
    if mask_s is not None and mask_s.sum() > 0:
        h, w  = mask_s.shape
        rgba  = np.zeros((h, w, 4),
                         dtype=np.float32)
        if color == 'green':
            rgba[:,:,1] = 1.0   # G channel
        elif color == 'red':
            rgba[:,:,0] = 1.0   # R channel
        elif color == 'blue':
            rgba[:,:,2] = 1.0   # B channel
        # Alpha only where mask is 1
        rgba[:,:,3] = mask_s.astype(
            np.float32) * alpha
        ax.imshow(rgba, interpolation='nearest')


def add_gt_contour(ax, gt_s):
    """Add yellow dashed GT contour like the tool."""
    if gt_s is not None and gt_s.sum() > 0:
        ax.contour(gt_s, levels=[0.5],
                   colors=['yellow'],
                   linewidths=1.8,
                   linestyles='--')


# ══════════════════════════════════════════════════════
# PART 1 — WORST CASES (3-panel, light background)
# ══════════════════════════════════════════════════════
def make_worst_case_figure(img_s, nn_s, ref_s,
                           gt_s, case_id, info,
                           outpath):
    """
    3-panel figure for worst cases:
    Left:   T1w MRI + GT yellow contour
    Middle: nnU-Net Stage 1 (RED filled mask)
    Right:  Refined Stage 2 (GREEN filled mask)
    Both middle and right also show GT contour.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('white')

    suptitle = (
        f"{case_id}  —  {info['note']}\n"
        f"nnU-Net:  Dice = {info['dice_nn']:.4f}  |  "
        f"HD95 = {info['hd_nn']:.2f} mm        "
        f"Refined:  Dice = {info['dice_ref']:.4f}  |  "
        f"HD95 = {info['hd_ref']:.2f} mm"
    )
    fig.suptitle(suptitle, fontsize=11,
                 fontweight='bold', y=1.02)

    # ── Panel 0: MRI + GT contour ──
    axes[0].imshow(img_s, cmap='gray')
    add_gt_contour(axes[0], gt_s)
    axes[0].set_title(
        "T1w MRI\n(GT contour = yellow dashed)",
        fontsize=11, pad=8)
    axes[0].axis('off')

    # ── Panel 1: nnU-Net (RED) + GT ──
    overlay_mask(axes[1], img_s, nn_s,
                 'red', alpha=0.45)
    add_gt_contour(axes[1], gt_s)
    axes[1].set_title(
        f"Stage 1 — nnU-Net\n"
        f"Dice = {info['dice_nn']:.4f}  |  "
        f"HD95 = {info['hd_nn']:.2f} mm",
        fontsize=11, pad=8)
    axes[1].axis('off')

    # ── Panel 2: Refined (GREEN) + GT ──
    overlay_mask(axes[2], img_s, ref_s,
                 'green', alpha=0.45)
    add_gt_contour(axes[2], gt_s)
    axes[2].set_title(
        f"Stage 2 — Refined\n"
        f"Dice = {info['dice_ref']:.4f}  |  "
        f"HD95 = {info['hd_ref']:.2f} mm",
        fontsize=11, pad=8)
    axes[2].axis('off')

    # ── Legend ──
    gt_p  = mpatches.Patch(
        edgecolor='yellow', facecolor='none',
        linewidth=2, linestyle='--',
        label='Ground Truth contour (yellow)')
    nn_p  = mpatches.Patch(
        facecolor='red', alpha=0.5,
        label='nnU-Net prediction (red)')
    ref_p = mpatches.Patch(
        facecolor='green', alpha=0.5,
        label='Refined prediction (green)')
    fig.legend(
        handles=[gt_p, nn_p, ref_p],
        loc='lower center', ncol=3,
        fontsize=10,
        bbox_to_anchor=(0.5, -0.06))

    plt.tight_layout()
    plt.savefig(outpath, dpi=150,
                bbox_inches='tight',
                facecolor='white')
    plt.close()
    print(f"  ✅ Saved: {outpath}")


# ══════════════════════════════════════════════════════
# PART 2 — TOP 5 COMBINED FIGURE (5 rows x 3 cols)
# ══════════════════════════════════════════════════════
def make_top5_combined(cases_dict, outpath):
    """
    5-row x 3-col figure for top 5 best cases.
    Col 0: T1w MRI + GT contour
    Col 1: nnU-Net (RED filled) + GT
    Col 2: Refined (GREEN filled) + GT
    """
    fig, axes = plt.subplots(5, 3,
                             figsize=(15, 24))
    fig.patch.set_facecolor('white')
    fig.suptitle(
        "Top 5 Most Improved Cases — "
        "Segmentation Mask Overlay\n"
        "Left: T1w MRI + GT (yellow dashed)  |  "
        "Middle: nnU-Net Stage 1 (red)  |  "
        "Right: Refined Stage 2 (green)",
        fontsize=13, fontweight='bold',
        y=1.005)

    # Column headers (row 0 only)
    col_titles = [
        "T1w MRI + GT contour",
        "Stage 1 — nnU-Net",
        "Stage 2 — Refined"
    ]

    for row, (case_id, info) in \
            enumerate(cases_dict.items()):
        print(f"  Processing {case_id}...")
        img_s, nn_s, ref_s, gt_s = load_case(
            case_id, info['slice'])

        # ── Col 0: MRI + GT ──
        axes[row, 0].imshow(img_s, cmap='gray')
        add_gt_contour(axes[row, 0], gt_s)
        axes[row, 0].set_ylabel(
            f"{case_id}\nΔ = {info['delta']:+.3f}",
            fontsize=10, rotation=0,
            labelpad=75, va='center',
            ha='right', color='black')
        if row == 0:
            axes[row, 0].set_title(
                col_titles[0],
                fontsize=11, pad=8)
        axes[row, 0].axis('off')

        # ── Col 1: nnU-Net (RED) + GT ──
        overlay_mask(axes[row, 1], img_s,
                     nn_s, 'red', alpha=0.45)
        add_gt_contour(axes[row, 1], gt_s)
        if row == 0:
            axes[row, 1].set_title(
                col_titles[1],
                fontsize=11, pad=8)
        axes[row, 1].set_xlabel(
            f"Dice = {info['dice_nn']:.4f}",
            fontsize=10)
        axes[row, 1].axis('off')

        # ── Col 2: Refined (GREEN) + GT ──
        overlay_mask(axes[row, 2], img_s,
                     ref_s, 'green', alpha=0.45)
        add_gt_contour(axes[row, 2], gt_s)
        if row == 0:
            axes[row, 2].set_title(
                col_titles[2],
                fontsize=11, pad=8)
        axes[row, 2].set_xlabel(
            f"Dice = {info['dice_ref']:.4f}",
            fontsize=10)
        axes[row, 2].axis('off')

    # Shared legend at bottom
    gt_p  = mpatches.Patch(
        edgecolor='yellow', facecolor='none',
        linewidth=2, linestyle='--',
        label='Ground Truth contour (yellow)')
    nn_p  = mpatches.Patch(
        facecolor='red', alpha=0.5,
        label='Stage 1 — nnU-Net (red)')
    ref_p = mpatches.Patch(
        facecolor='green', alpha=0.5,
        label='Stage 2 — Refined (green)')
    fig.legend(
        handles=[gt_p, nn_p, ref_p],
        loc='lower center', ncol=3,
        fontsize=12,
        bbox_to_anchor=(0.5, -0.005))

    plt.tight_layout()
    plt.savefig(outpath, dpi=150,
                bbox_inches='tight',
                facecolor='white')
    plt.close()
    print(f"✅ Saved: {outpath}")


# ══════════════════════════════════════════════════════
# MAIN — RUN ALL
# ══════════════════════════════════════════════════════
print("=" * 55)
print("GENERATING ALL THESIS OVERLAY FIGURES")
print("=" * 55)

# ── Worst cases ──
print("\n── PART 1: Worst case figures ──")
for case_id, info in WORST_CASES.items():
    print(f"\nProcessing {case_id}...")
    img_s, nn_s, ref_s, gt_s = load_case(
        case_id, info['slice'])
    outpath = os.path.join(
        OUTPUT_DIR,
        f"{case_id}_worst_case_overlay.png")
    make_worst_case_figure(
        img_s, nn_s, ref_s, gt_s,
        case_id, info, outpath)

# ── Top 5 combined ──
print("\n── PART 2: Top 5 combined figure ──")
outpath_top5 = os.path.join(
    OUTPUT_DIR,
    "top5_combined_overlay_v3.png")
make_top5_combined(TOP5_CASES, outpath_top5)

# ── Summary ──
print("\n" + "=" * 55)
print("ALL DONE! Files saved:")
print(f"  {OUTPUT_DIR}\\")
print(f"    case_0049_worst_case_overlay.png")
print(f"    case_0070_worst_case_overlay.png")
print(f"    top5_combined_overlay_v3.png")
print("=" * 55)