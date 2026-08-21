# metrics.py
# All evaluation metrics used in the thesis
# ─────────────────────────────────────────────────────────────

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_fill_holes


def dice_score(pred, gt, smooth=1e-6):
    """
    Volumetric Dice Similarity Coefficient.
    pred: numpy array, thresholded binary mask
    gt:   numpy array, ground truth binary mask
    """
    pred = (pred > 0.5).astype(np.float32)
    gt   = (gt   > 0  ).astype(np.float32)

    intersection = np.sum(pred * gt)
    return (2.0 * intersection + smooth) / (np.sum(pred) + np.sum(gt) + smooth)


def hausdorff_distance_95(pred, gt):
    """
    95th percentile Hausdorff Distance (HD95).
    Standard metric in medical image segmentation papers.
    Lower is better.
    Unit: voxels (multiply by voxel spacing for mm)
    """
    pred_bin = (pred > 0.5).astype(bool)
    gt_bin   = (gt   > 0  ).astype(bool)

    # Handle empty predictions
    if not np.any(pred_bin):
        print("  WARNING: Empty prediction mask for HD95")
        return float('inf')
    if not np.any(gt_bin):
        print("  WARNING: Empty ground truth mask for HD95")
        return float('inf')

    pred_pts = np.argwhere(pred_bin)
    gt_pts   = np.argwhere(gt_bin)

    # Build KD-Trees for fast nearest neighbor lookup
    tree_gt   = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)

    # Distance from each pred point to nearest gt point
    dist_pred_to_gt, _ = tree_gt.query(pred_pts)
    # Distance from each gt point to nearest pred point
    dist_gt_to_pred, _ = tree_pred.query(gt_pts)

    # 95th percentile in both directions
    hd95 = max(
        np.percentile(dist_pred_to_gt, 95),
        np.percentile(dist_gt_to_pred, 95)
    )
    return float(hd95)


def average_surface_distance(pred, gt):
    """
    Average Symmetric Surface Distance (ASSD).
    Measures average boundary alignment.
    Lower is better.
    """
    pred_bin = (pred > 0.5).astype(bool)
    gt_bin   = (gt   > 0  ).astype(bool)

    if not np.any(pred_bin) or not np.any(gt_bin):
        return float('inf')

    pred_pts = np.argwhere(pred_bin)
    gt_pts   = np.argwhere(gt_bin)

    tree_gt   = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)

    dist_pred_to_gt, _ = tree_gt.query(pred_pts)
    dist_gt_to_pred, _ = tree_pred.query(gt_pts)

    assd = (np.mean(dist_pred_to_gt) + np.mean(dist_gt_to_pred)) / 2.0
    return float(assd)


def volume_similarity(pred, gt):
    """
    Volume Similarity score.
    1.0 = perfect volume match, 0.0 = completely different volumes.
    """
    pred_vol = float(np.sum(pred > 0.5))
    gt_vol   = float(np.sum(gt   > 0  ))

    if pred_vol + gt_vol == 0:
        return 1.0

    return 1.0 - abs(pred_vol - gt_vol) / (pred_vol + gt_vol)


def sensitivity(pred, gt):
    """
    Sensitivity / Recall / True Positive Rate.
    How much of the GT kidney did we capture?
    """
    pred_bin = (pred > 0.5).astype(np.uint8)
    gt_bin   = (gt   > 0  ).astype(np.uint8)

    tp = float(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fn = float(np.sum((pred_bin == 0) & (gt_bin == 1)))
    return tp / (tp + fn + 1e-8)


def specificity(pred, gt):
    """
    Specificity / True Negative Rate.
    How well do we avoid false positives?
    """
    pred_bin = (pred > 0.5).astype(np.uint8)
    gt_bin   = (gt   > 0  ).astype(np.uint8)

    tn = float(np.sum((pred_bin == 0) & (gt_bin == 0)))
    fp = float(np.sum((pred_bin == 1) & (gt_bin == 0)))
    return tn / (tn + fp + 1e-8)


def precision(pred, gt):
    """
    Precision / Positive Predictive Value.
    """
    pred_bin = (pred > 0.5).astype(np.uint8)
    gt_bin   = (gt   > 0  ).astype(np.uint8)

    tp = float(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fp = float(np.sum((pred_bin == 1) & (gt_bin == 0)))
    return tp / (tp + fp + 1e-8)


def compute_all_metrics(pred, gt):
    """
    Compute all metrics at once.
    Returns a dictionary.

    Usage:
        metrics = compute_all_metrics(pred_volume, gt_volume)
        print(metrics['dice'])
        print(metrics['hd95'])
    """
    print("    Computing Dice...", end=" ")
    d = dice_score(pred, gt)
    print(f"{d:.4f}")

    print("    Computing HD95...", end=" ")
    h = hausdorff_distance_95(pred, gt)
    print(f"{h:.4f}")

    print("    Computing ASSD...", end=" ")
    a = average_surface_distance(pred, gt)
    print(f"{a:.4f}")

    return {
        'dice':        d,
        'hd95':        h,
        'assd':        a,
        'vol_sim':     volume_similarity(pred, gt),
        'sensitivity': sensitivity(pred, gt),
        'specificity': specificity(pred, gt),
        'precision':   precision(pred, gt),
    }


# ─────────────────────────────────────────────────────────────
# Quick test — run this file directly to verify it works
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing metrics.py...")

    # Create fake 3D volumes
    pred = np.zeros((100, 100, 50))
    gt   = np.zeros((100, 100, 50))

    # Fake kidney region
    pred[30:70, 30:70, 10:40] = 1
    gt  [32:72, 32:72, 10:40] = 1  # slightly offset

    metrics = compute_all_metrics(pred, gt)

    print("\n--- Metrics Output ---")
    for k, v in metrics.items():
        print(f"  {k:<15}: {v:.4f}")

    print("\nmetrics.py is working correctly!")