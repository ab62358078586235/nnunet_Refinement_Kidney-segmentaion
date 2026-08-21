# generate_interactive_figure.py
# Generates ALL interactive correction figures
# with complete 5-case data
# Run: python generate_interactive_figure.py

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

OUTPUT_DIR = (r"D:\nnUNet\refinement_project"
              r"\results\thesis_figures")

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# REAL DATA FROM YOUR SCREENSHOTS — ALL 5 CASES
# ============================================================

cases     = ['Case 025', 'Case 034',
             'Case 047', 'Case 060', 'Case 096']

nn_dices  = [0.3685, 0.4361, 0.3718,
             0.4088, 0.7000]
ref_dices = [0.9098, 0.8508, 0.9375,
             0.9069, 0.9315]
int_dices = [0.9810, 0.9810, 0.9790,
             0.9790, 0.9780]

slice6    = [0.981, 0.982, 0.966,
             0.972, 0.976]
slice8    = [0.981, 0.981, 0.979,
             0.979, 0.978]

# Computed values
mean_nn  = np.mean(nn_dices)
mean_ref = np.mean(ref_dices)
mean_int = np.mean(int_dices)

print(f"Data loaded for {len(cases)} cases")
print(f"Mean nnUNet:      {mean_nn:.4f}")
print(f"Mean Refined:     {mean_ref:.4f}")
print(f"Mean Interactive: {mean_int:.4f}")
print(f"Generating figures...")

# ============================================================
# FIGURE 4.10 — Three Stage Bar Chart (all 5 cases)
# ============================================================

fig, ax = plt.subplots(figsize=(16, 8))
fig.patch.set_facecolor('white')
ax.set_facecolor('#f8f9fa')

x = np.arange(len(cases))
w = 0.25

b1 = ax.bar(x - w, nn_dices,
            width=w,
            label=f'Stage 1: nnU-Net'
                  f'  (Mean: {mean_nn:.4f})',
            color='#5b8dd9',
            edgecolor='white',
            linewidth=1.5, zorder=3)

b2 = ax.bar(x, ref_dices,
            width=w,
            label=f'Stage 2: Refinement'
                  f'  (Mean: {mean_ref:.4f})',
            color='#ff9800',
            edgecolor='white',
            linewidth=1.5, zorder=3)

b3 = ax.bar(x + w, int_dices,
            width=w,
            label=f'Stage 3: Interactive'
                  f'  (Mean: {mean_int:.4f})',
            color='#4caf50',
            edgecolor='white',
            linewidth=1.5, zorder=3)

# Value labels on each bar
for bar in b1:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.008,
            f'{bar.get_height():.3f}',
            ha='center', va='bottom',
            fontsize=10, fontweight='bold',
            color='#1a1a1a')

for bar in b2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.008,
            f'{bar.get_height():.3f}',
            ha='center', va='bottom',
            fontsize=10, fontweight='bold',
            color='#1a1a1a')

for bar in b3:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.008,
            f'{bar.get_height():.3f}',
            ha='center', va='bottom',
            fontsize=10, fontweight='bold',
            color='#1a1a1a')

# Delta annotations above Stage 3 bars
for i, (nn, inter) in enumerate(
        zip(nn_dices, int_dices)):
    ax.text(i + w, inter + 0.030,
            f'Δ={inter-nn:+.3f}',
            ha='center', fontsize=9,
            color='#2e7d32',
            fontweight='bold')

# Mean lines
ax.axhline(y=mean_nn,
           color='#5b8dd9',
           linestyle=':', linewidth=1.5,
           alpha=0.6)
ax.axhline(y=mean_ref,
           color='#ff9800',
           linestyle=':', linewidth=1.5,
           alpha=0.6)
ax.axhline(y=mean_int,
           color='#4caf50',
           linestyle=':', linewidth=1.5,
           alpha=0.6)

# Clinical threshold
ax.axhline(y=0.80, color='red',
           linestyle='--', linewidth=2,
           alpha=0.6, zorder=2)
ax.text(4.55, 0.808,
        'Clinical\nthreshold\n(0.80)',
        fontsize=9, color='red',
        style='italic')

ax.set_xticks(x)
ax.set_xticklabels(cases, fontsize=13)
ax.set_ylabel('Dice Similarity Coefficient',
              fontsize=13)
ax.set_title(
    'Three-Stage Pipeline Performance — '
    'Interactive Correction Results\n'
    '5 Selected Internal Cases with '
    'Ground Truth Validation',
    fontsize=14, fontweight='bold', pad=15)
ax.set_ylim(0, 1.08)
ax.legend(fontsize=11, loc='lower right')
ax.yaxis.grid(True, alpha=0.4, zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(
    f"{OUTPUT_DIR}\\fig4_10_interactive_results.png",
    dpi=300, bbox_inches='tight',
    facecolor='white')
plt.close()
print("✅ Figure 4.10 saved")

# ============================================================
# FIGURE 4.11 — Slice Consistency
# ============================================================

fig, ax = plt.subplots(figsize=(13, 7))
fig.patch.set_facecolor('white')
ax.set_facecolor('#f8f9fa')

x = np.arange(len(cases))
w = 0.3

b1 = ax.bar(x - w/2, slice6,
            width=w,
            label='Slice 6 (mid-lower)',
            color='#4caf50',
            edgecolor='white',
            linewidth=1.5, zorder=3,
            alpha=0.85)

b2 = ax.bar(x + w/2, slice8,
            width=w,
            label='Slice 8 (mid-upper)',
            color='#1b5e20',
            edgecolor='white',
            linewidth=1.5, zorder=3,
            alpha=0.85)

for bar in b1:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.0005,
            f'{bar.get_height():.3f}',
            ha='center', va='bottom',
            fontsize=11, fontweight='bold',
            color='#1a1a1a')

for bar in b2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.0005,
            f'{bar.get_height():.3f}',
            ha='center', va='bottom',
            fontsize=11, fontweight='bold',
            color='#1a1a1a')

# Consistency difference annotations
for i, (s6, s8) in enumerate(
        zip(slice6, slice8)):
    diff = abs(s6 - s8)
    ax.text(i, max(s6, s8) + 0.003,
            f'|Δ|={diff:.3f}',
            ha='center', fontsize=9,
            color='#666666',
            style='italic')

# Mean lines
ax.axhline(y=np.mean(slice6),
           color='#4caf50',
           linestyle='--', linewidth=1.8,
           alpha=0.6,
           label=f'Mean S6: {np.mean(slice6):.3f}')
ax.axhline(y=np.mean(slice8),
           color='#1b5e20',
           linestyle='--', linewidth=1.8,
           alpha=0.6,
           label=f'Mean S8: {np.mean(slice8):.3f}')

ax.set_xticks(x)
ax.set_xticklabels(cases, fontsize=13)
ax.set_ylabel('Interactive Dice Score',
              fontsize=13)
ax.set_title(
    'Slice-Level Consistency of Interactive Correction\n'
    'Comparing Slice 6 and Slice 8 per Case',
    fontsize=14, fontweight='bold', pad=15)
ax.set_ylim(0.950, 0.995)
ax.legend(fontsize=11, loc='lower right')
ax.yaxis.grid(True, alpha=0.4, zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(axis='y', labelsize=11)

plt.tight_layout()
plt.savefig(
    f"{OUTPUT_DIR}\\fig4_11_slice_consistency.png",
    dpi=300, bbox_inches='tight',
    facecolor='white')
plt.close()
print("✅ Figure 4.11 saved")

# ============================================================
# FIGURE 4.12 — Progressive Improvement Line Plot
# ============================================================

fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor('white')
ax.set_facecolor('#f8f9fa')

stage_labels = ['Stage 1\nnnU-Net',
                'Stage 2\nRefinement',
                'Stage 3\nInteractive']
x_pos = [0, 1, 2]

colors_cases = ['#e53935', '#8e24aa',
                '#1e88e5', '#00897b',
                '#f57c00']
markers      = ['o', 's', '^', 'D', 'P']

for case, nn, ref, inter, col, mk in zip(
        cases, nn_dices, ref_dices,
        int_dices, colors_cases, markers):
    y_vals = [nn, ref, inter]
    ax.plot(x_pos, y_vals,
            color=col, linewidth=2.5,
            marker=mk, markersize=13,
            label=case, zorder=3)
    # Start label
    ax.text(-0.08, nn,
            f'{nn:.3f}',
            va='center', ha='right',
            fontsize=10, color=col,
            fontweight='bold')
    # End label
    ax.text(2.06, inter,
            f'{inter:.3f}',
            va='center', ha='left',
            fontsize=10, color=col,
            fontweight='bold')

# Mean trajectory
mean_traj = [mean_nn, mean_ref, mean_int]
ax.plot(x_pos, mean_traj,
        color='#333333', linewidth=3.5,
        linestyle='--',
        marker='*', markersize=18,
        label=f'Mean trajectory',
        zorder=4, alpha=0.8)

# Clinical threshold
ax.axhline(y=0.80, color='red',
           linestyle='--', linewidth=2,
           alpha=0.5, zorder=2)
ax.text(2.12, 0.807,
        'Clinical\nthreshold\n(0.80)',
        fontsize=9, color='red',
        style='italic')

# Shaded improvement region
ax.fill_between(
    x_pos,
    [mean_nn, mean_ref, mean_int],
    [mean_nn]*3,
    alpha=0.08, color='#4caf50')

ax.set_xticks(x_pos)
ax.set_xticklabels(stage_labels, fontsize=14)
ax.set_ylabel('Dice Similarity Coefficient',
              fontsize=13)
ax.set_title(
    'Progressive Improvement Across Pipeline Stages\n'
    'Per-Case Trajectory from nnU-Net to Interactive Correction',
    fontsize=14, fontweight='bold', pad=15)
ax.set_ylim(0.28, 1.05)
ax.set_xlim(-0.3, 2.5)
ax.legend(fontsize=11, loc='center right',
          bbox_to_anchor=(1.0, 0.45))
ax.yaxis.grid(True, alpha=0.4, zorder=0)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig(
    f"{OUTPUT_DIR}\\fig4_12_progression.png",
    dpi=300, bbox_inches='tight',
    facecolor='white')
plt.close()
print("✅ Figure 4.12 saved")

# ============================================================
# FIGURE 4.13 — Summary Statistics Bar
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.patch.set_facecolor('white')
fig.suptitle(
    'Interactive Correction Summary Statistics\n'
    '5 Selected Cases — All Three Pipeline Stages',
    fontsize=14, fontweight='bold', y=1.02)

stage_names  = ['nnU-Net\n(Stage 1)',
                'Refinement\n(Stage 2)',
                'Interactive\n(Stage 3)']
stage_means  = [mean_nn, mean_ref, mean_int]
stage_stds   = [np.std(nn_dices),
                np.std(ref_dices),
                np.std(int_dices)]
stage_colors = ['#5b8dd9', '#ff9800', '#4caf50']

# Plot 1 — Mean Dice
axes[0].set_facecolor('#f8f9fa')
bars = axes[0].bar(
    range(3), stage_means,
    color=stage_colors,
    edgecolor='white',
    linewidth=1.5,
    yerr=stage_stds,
    capsize=8,
    error_kw={'linewidth': 2,
              'color': '#333333'},
    zorder=3)
for bar, val, std in zip(
        bars, stage_means, stage_stds):
    axes[0].text(
        bar.get_x() + bar.get_width()/2,
        val + std + 0.015,
        f'{val:.4f}',
        ha='center', va='bottom',
        fontsize=11, fontweight='bold')
axes[0].set_xticks(range(3))
axes[0].set_xticklabels(
    stage_names, fontsize=10)
axes[0].set_ylabel('Mean Dice', fontsize=12)
axes[0].set_title('Mean Dice ± Std',
                  fontsize=12, fontweight='bold')
axes[0].set_ylim(0, 1.10)
axes[0].axhline(y=0.80, color='red',
                linestyle='--', alpha=0.5)
axes[0].yaxis.grid(True, alpha=0.4)
axes[0].set_axisbelow(True)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# Plot 2 — Min Dice
stage_mins = [min(nn_dices), min(ref_dices),
              min(int_dices)]
axes[1].set_facecolor('#f8f9fa')
bars2 = axes[1].bar(
    range(3), stage_mins,
    color=stage_colors,
    edgecolor='white',
    linewidth=1.5, zorder=3)
for bar, val in zip(bars2, stage_mins):
    axes[1].text(
        bar.get_x() + bar.get_width()/2,
        val + 0.01,
        f'{val:.4f}',
        ha='center', va='bottom',
        fontsize=11, fontweight='bold')
axes[1].set_xticks(range(3))
axes[1].set_xticklabels(
    stage_names, fontsize=10)
axes[1].set_ylabel('Minimum Dice', fontsize=12)
axes[1].set_title('Minimum Dice Score',
                  fontsize=12, fontweight='bold')
axes[1].set_ylim(0, 1.05)
axes[1].axhline(y=0.80, color='red',
                linestyle='--', alpha=0.5)
axes[1].yaxis.grid(True, alpha=0.4)
axes[1].set_axisbelow(True)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

# Plot 3 — Max Dice
stage_maxs = [max(nn_dices), max(ref_dices),
              max(int_dices)]
axes[2].set_facecolor('#f8f9fa')
bars3 = axes[2].bar(
    range(3), stage_maxs,
    color=stage_colors,
    edgecolor='white',
    linewidth=1.5, zorder=3)
for bar, val in zip(bars3, stage_maxs):
    axes[2].text(
        bar.get_x() + bar.get_width()/2,
        val + 0.003,
        f'{val:.4f}',
        ha='center', va='bottom',
        fontsize=11, fontweight='bold')
axes[2].set_xticks(range(3))
axes[2].set_xticklabels(
    stage_names, fontsize=10)
axes[2].set_ylabel('Maximum Dice', fontsize=12)
axes[2].set_title('Maximum Dice Score',
                  fontsize=12, fontweight='bold')
axes[2].set_ylim(0, 1.02)
axes[2].yaxis.grid(True, alpha=0.4)
axes[2].set_axisbelow(True)
axes[2].spines['top'].set_visible(False)
axes[2].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(
    f"{OUTPUT_DIR}\\fig4_13_summary_stats.png",
    dpi=300, bbox_inches='tight',
    facecolor='white')
plt.close()
print("✅ Figure 4.13 saved")

# ============================================================
# PRINT COMPLETE SUMMARY TABLE
# ============================================================

print(f"\n{'='*65}")
print(f"COMPLETE INTERACTIVE RESULTS SUMMARY")
print(f"{'='*65}")
print(f"{'Case':<12} {'nnUNet':>8} {'Refined':>9} "
      f"{'Int(s6)':>9} {'Int(s8)':>9} "
      f"{'Δ(NN→Int)':>10}")
print(f"{'-'*65}")

for c, nn, ref, s6, s8 in zip(
        cases, nn_dices, ref_dices,
        slice6, slice8):
    int_mean = (s6 + s8) / 2
    delta    = int_mean - nn
    print(f"{c:<12} {nn:>8.4f} {ref:>9.4f} "
          f"{s6:>9.3f} {s8:>9.3f} "
          f"{delta:>+10.4f}")

print(f"{'-'*65}")
print(f"{'Mean':<12} {mean_nn:>8.4f} "
      f"{mean_ref:>9.4f} "
      f"{np.mean(slice6):>9.3f} "
      f"{np.mean(slice8):>9.3f} "
      f"{mean_int-mean_nn:>+10.4f}")

print(f"\n{'='*65}")
print(f"KEY FINDINGS:")
print(f"  All cases exceeded clinical threshold (0.80) ✅")
print(f"  Slice consistency max diff: "
      f"{max(abs(s6-s8) for s6,s8 in zip(slice6,slice8)):.3f} ✅")
print(f"  Mean improvement nnUNet→Interactive: "
      f"{mean_int-mean_nn:+.4f} ✅")
print(f"  case_0096 (was problem case): "
      f"0.70→0.93→0.978 ✅")
print(f"{'='*65}")

print(f"\nAll figures saved to:")
print(f"{OUTPUT_DIR}")
print(f"\nFigures generated:")
print(f"  fig4_10_interactive_results.png")
print(f"  fig4_11_slice_consistency.png")
print(f"  fig4_12_progression.png")
print(f"  fig4_13_summary_stats.png")