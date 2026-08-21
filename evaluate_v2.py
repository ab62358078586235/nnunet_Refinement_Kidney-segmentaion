# evaluate_v2.py
# Full evaluation with all metrics + plots
# ─────────────────────────────────────────────────────────────

import os
import csv
import json
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from metrics import compute_all_metrics


# ─────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────
def evaluate(data_dir, pred_dir, refined_dir, output_dir):
    """
    Compare nnUNet vs Refined on all test cases.
    Computes: Dice, HD95, ASSD, VolSim, Sensitivity, Specificity.
    Saves CSV, JSON summary, and plots.
    """
    os.makedirs(output_dir, exist_ok=True)

    cases      = sorted(os.listdir(os.path.join(data_dir, "images")))
    test_cases = cases[7:]

    all_results = []

    print("=" * 70)
    print("EVALUATION: nnUNet vs Refined Segmentation")
    print("=" * 70)
    print(f"Test cases   : {test_cases}")
    print(f"Refined dir  : {refined_dir}")
    print(f"Output dir   : {output_dir}")
    print("=" * 70)

    for case in test_cases:
        print(f"\nCase: {case}")
        print("-" * 40)

        gt      = nib.load(
                    os.path.join(data_dir, "labels", case)
                  ).get_fdata()
        nnunet  = nib.load(
                    os.path.join(pred_dir, case)
                  ).get_fdata()
        refined = nib.load(
                    os.path.join(refined_dir, case)
                  ).get_fdata()

        print("  nnUNet metrics:")
        nn_metrics = compute_all_metrics(nnunet, gt)

        print("  Refined metrics:")
        rf_metrics = compute_all_metrics(refined, gt)

        row = {
            'case'               : case,
            'nnunet_dice'        : nn_metrics['dice'],
            'refined_dice'       : rf_metrics['dice'],
            'delta_dice'         : rf_metrics['dice']        - nn_metrics['dice'],
            'nnunet_hd95'        : nn_metrics['hd95'],
            'refined_hd95'       : rf_metrics['hd95'],
            'delta_hd95'         : rf_metrics['hd95']        - nn_metrics['hd95'],
            'nnunet_assd'        : nn_metrics['assd'],
            'refined_assd'       : rf_metrics['assd'],
            'delta_assd'         : rf_metrics['assd']        - nn_metrics['assd'],
            'nnunet_sensitivity' : nn_metrics['sensitivity'],
            'refined_sensitivity': rf_metrics['sensitivity'],
            'nnunet_specificity' : nn_metrics['specificity'],
            'refined_specificity': rf_metrics['specificity'],
            'nnunet_vol_sim'     : nn_metrics['vol_sim'],
            'refined_vol_sim'    : rf_metrics['vol_sim'],
            'nnunet_precision'   : nn_metrics['precision'],
            'refined_precision'  : rf_metrics['precision'],
        }
        all_results.append(row)

        # Print per-case summary
        print(f"\n  RESULTS SUMMARY:")
        print(f"  {'Metric':<12} {'nnUNet':>10} {'Refined':>10} {'Delta':>10}")
        print(f"  {'-'*44}")
        print(f"  {'Dice':<12} {nn_metrics['dice']:>10.4f} "
              f"{rf_metrics['dice']:>10.4f} "
              f"{row['delta_dice']:>+10.4f}")
        print(f"  {'HD95':<12} {nn_metrics['hd95']:>10.2f} "
              f"{rf_metrics['hd95']:>10.2f} "
              f"{row['delta_hd95']:>+10.2f}")
        print(f"  {'ASSD':<12} {nn_metrics['assd']:>10.2f} "
              f"{rf_metrics['assd']:>10.2f} "
              f"{row['delta_assd']:>+10.2f}")
        print(f"  {'Sensitivity':<12} {nn_metrics['sensitivity']:>10.4f} "
              f"{rf_metrics['sensitivity']:>10.4f}")
        print(f"  {'Specificity':<12} {nn_metrics['specificity']:>10.4f} "
              f"{rf_metrics['specificity']:>10.4f}")

    # ── Overall Summary ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("OVERALL SUMMARY (Mean ± Std across test cases)")
    print("=" * 70)
    print(f"{'Metric':<12} {'nnUNet Mean':>12} {'nnUNet Std':>12} "
          f"{'Refined Mean':>14} {'Refined Std':>12} {'Delta':>10}")
    print("-" * 70)

    summary = {}
    for metric in ['dice', 'hd95', 'assd']:
        nn_vals  = [r[f'nnunet_{metric}']  for r in all_results]
        rf_vals  = [r[f'refined_{metric}'] for r in all_results]
        deltas   = [r[f'delta_{metric}']   for r in all_results]

        summary[metric] = {
            'nnunet_mean' : float(np.mean(nn_vals)),
            'nnunet_std'  : float(np.std(nn_vals)),
            'refined_mean': float(np.mean(rf_vals)),
            'refined_std' : float(np.std(rf_vals)),
            'delta_mean'  : float(np.mean(deltas)),
        }

        print(f"{metric.upper():<12} "
              f"{np.mean(nn_vals):>12.4f} "
              f"{np.std(nn_vals):>12.4f} "
              f"{np.mean(rf_vals):>14.4f} "
              f"{np.std(rf_vals):>12.4f} "
              f"{np.mean(deltas):>+10.4f}")

    # Count improvements
    dice_improved = sum(
        1 for r in all_results if r['delta_dice'] > 0
    )
    hd95_improved = sum(
        1 for r in all_results if r['delta_hd95'] < 0
    )
    print(f"\nDice improved : {dice_improved}/{len(all_results)} cases")
    print(f"HD95 improved : {hd95_improved}/{len(all_results)} cases")

    # ── Save CSV ──────────────────────────────────────────────
    csv_path = os.path.join(output_dir, "evaluation_results.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nCSV saved    : {csv_path}")

    # ── Save JSON summary ─────────────────────────────────────
    json_path = os.path.join(output_dir, "summary.json")
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"JSON saved   : {json_path}")

    # ── Generate Plots ────────────────────────────────────────
    plot_results(all_results, output_dir)

    return all_results, summary


# ─────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────
def plot_results(results, output_dir):
    """Generate publication-quality comparison plots."""

    cases  = [r['case'].replace('.nii.gz', '') for r in results]
    x      = np.arange(len(cases))
    width  = 0.35

    # ── Plot 1: Dice Score Comparison ─────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))

    nn_dice = [r['nnunet_dice']  for r in results]
    rf_dice = [r['refined_dice'] for r in results]

    bars1 = ax.bar(x - width/2, nn_dice, width,
                   label='nnU-Net',  color='steelblue',  alpha=0.85)
    bars2 = ax.bar(x + width/2, rf_dice, width,
                   label='Refined',  color='darkorange', alpha=0.85)

    # Add value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{bar.get_height():.3f}',
                ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{bar.get_height():.3f}',
                ha='center', va='bottom', fontsize=8)

    # Mean lines
    ax.axhline(y=np.mean(nn_dice), color='steelblue',
               linestyle='--', alpha=0.6,
               label=f'nnU-Net mean={np.mean(nn_dice):.4f}')
    ax.axhline(y=np.mean(rf_dice), color='darkorange',
               linestyle='--', alpha=0.6,
               label=f'Refined mean={np.mean(rf_dice):.4f}')

    ax.set_xlabel('Test Cases', fontsize=12)
    ax.set_ylabel('Dice Score', fontsize=12)
    ax.set_title('Dice Score: nnU-Net vs Refined Segmentation',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=30, ha='right')
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    plt.tight_layout()
    path1 = os.path.join(output_dir, "plot_dice_comparison.png")
    plt.savefig(path1, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved   : {path1}")

    # ── Plot 2: Per-case Delta Dice ───────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))

    deltas = [r['delta_dice'] for r in results]
    colors = ['green' if d > 0 else 'red' for d in deltas]

    bars = ax.bar(x, deltas, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    # Value labels
    for bar, d in zip(bars, deltas):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.001 if d >= 0 else -0.003),
                f'{d:+.4f}',
                ha='center',
                va='bottom' if d >= 0 else 'top',
                fontsize=9)

    ax.axhline(y=0, color='black', linewidth=1.0)
    ax.axhline(y=np.mean(deltas), color='blue',
               linestyle='--', linewidth=1.5,
               label=f'Mean Δ = {np.mean(deltas):+.4f}')

    green_patch = mpatches.Patch(color='green', alpha=0.8, label='Improved')
    red_patch   = mpatches.Patch(color='red',   alpha=0.8, label='Degraded')
    ax.legend(handles=[green_patch, red_patch,
              plt.Line2D([0], [0], color='blue',
              linestyle='--', label=f'Mean Δ={np.mean(deltas):+.4f}')],
              fontsize=10)

    ax.set_xlabel('Test Cases', fontsize=12)
    ax.set_ylabel('Δ Dice (Refined − nnUNet)', fontsize=12)
    ax.set_title('Per-Case Dice Score Improvement',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=30, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    plt.tight_layout()
    path2 = os.path.join(output_dir, "plot_delta_dice.png")
    plt.savefig(path2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved   : {path2}")

    # ── Plot 3: Multi-Metric Comparison ──────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    metrics_info = [
        ('dice',        'Dice Score',  'Higher is better', True),
        ('hd95',        'HD95 (voxels)', 'Lower is better', False),
        ('assd',        'ASSD (voxels)', 'Lower is better', False),
    ]

    for idx, (metric, label, note, higher_better) in enumerate(metrics_info):
        ax = axes[idx]

        nn_vals = [r[f'nnunet_{metric}']  for r in results]
        rf_vals = [r[f'refined_{metric}'] for r in results]

        ax.bar(x - width/2, nn_vals, width,
               label='nnU-Net',  color='steelblue',  alpha=0.85)
        ax.bar(x + width/2, rf_vals, width,
               label='Refined',  color='darkorange', alpha=0.85)

        ax.set_title(f'{label}\n({note})',
                     fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(cases, rotation=45, ha='right', fontsize=8)
        ax.legend(fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.4)

        # Annotation
        nn_mean = np.mean(nn_vals)
        rf_mean = np.mean(rf_vals)
        ax.set_xlabel(
            f'nnU-Net mean={nn_mean:.3f} | Refined mean={rf_mean:.3f}',
            fontsize=8
        )

    plt.suptitle('Multi-Metric Evaluation: nnU-Net vs Refined',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    path3 = os.path.join(output_dir, "plot_multi_metric.png")
    plt.savefig(path3, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved   : {path3}")

    # ── Plot 4: Training Loss Curve ───────────────────────────
    runs_dir = "D:/nnUNet/refinement_project/runs"
    all_runs = sorted(os.listdir(runs_dir))
    history_path = os.path.join(runs_dir, all_runs[-1], "history.json")

    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)

        fig, ax1 = plt.subplots(figsize=(12, 5))

        epochs = range(1, len(history['train_loss']) + 1)

        color1 = 'steelblue'
        ax1.plot(epochs, history['train_loss'],
                 color=color1, linewidth=2, label='Training Loss')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12, color=color1)
        ax1.tick_params(axis='y', labelcolor=color1)

        # Mark best epoch
        best_epoch = history['train_loss'].index(
            min(history['train_loss'])
        ) + 1
        best_loss = min(history['train_loss'])
        ax1.axvline(x=best_epoch, color='red',
                    linestyle='--', alpha=0.7,
                    label=f'Best epoch={best_epoch} (loss={best_loss:.5f})')
        ax1.scatter([best_epoch], [best_loss],
                    color='red', s=100, zorder=5)

        # LR on second axis
        ax2 = ax1.twinx()
        color2 = 'darkorange'
        ax2.plot(epochs, history['lr'],
                 color=color2, linewidth=1.5,
                 linestyle=':', label='Learning Rate')
        ax2.set_ylabel('Learning Rate', fontsize=12, color=color2)
        ax2.tick_params(axis='y', labelcolor=color2)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2,
                   fontsize=10, loc='upper right')

        ax1.set_title('Training Loss & Learning Rate Curve',
                      fontsize=14, fontweight='bold')
        ax1.grid(linestyle='--', alpha=0.4)

        plt.tight_layout()
        path4 = os.path.join(output_dir, "plot_training_curve.png")
        plt.savefig(path4, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Plot saved   : {path4}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    DATA_DIR    = "D:/nnUNet/refinement_project/dataset"
    PRED_DIR    = "D:/nnUNet/refinement_project/dataset/preds"
    REFINED_DIR = "D:/nnUNet/refinement_project/results/refined_v2"
    OUTPUT_DIR  = "D:/nnUNet/refinement_project/results/evaluation_v2"

    results, summary = evaluate(
        data_dir    = DATA_DIR,
        pred_dir    = PRED_DIR,
        refined_dir = REFINED_DIR,
        output_dir  = OUTPUT_DIR
    )

    print("\n" + "=" * 70)
    print("ALL DONE!")
    print("=" * 70)
    print(f"Results saved to: {OUTPUT_DIR}")
    print("\nFiles generated:")
    print("  evaluation_results.csv")
    print("  summary.json")
    print("  plot_dice_comparison.png")
    print("  plot_delta_dice.png")
    print("  plot_multi_metric.png")
    print("  plot_training_curve.png")