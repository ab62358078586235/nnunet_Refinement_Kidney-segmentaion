# show_ablation.py
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = "D:/nnUNet/refinement_project/results/ablation"

# Read results
csv_path = os.path.join(OUTPUT_DIR, "ablation_results.csv")
results  = []
with open(csv_path, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        results.append(row)

print()
print("=" * 70)
print("ABLATION STUDY RESULTS")
print("=" * 70)
print()
print("{:<30} {:>10} {:>12} {:>12} {:>10}".format(
    "Configuration", "Params",
    "nnUNet Dice", "Ref Dice", "Delta"
))
print("-" * 70)

for r in results:
    delta = float(r['delta'])
    sign  = "+" if delta >= 0 else ""
    print("{:<30} {:>10} {:>12} {:>12} {:>10}".format(
        r['config'],
        r['parameters'],
        r['nn_dice'],
        r['ref_dice'],
        sign + str(round(delta, 4))
    ))

print("-" * 70)
print()

# Find best
best = max(results, key=lambda r: float(r['delta']))
print("Best configuration : " + best['config'])
print("Best delta         : " + str(best['delta']))
print("Best refined Dice  : " + str(best['ref_dice']))
print()

# Print thesis table format
print("=" * 70)
print("THESIS TABLE FORMAT")
print("=" * 70)
print()
print("| Configuration | Parameters | nnUNet Dice | Refined Dice | Delta |")
print("|---|---|---|---|---|")
for r in results:
    delta = float(r['delta'])
    sign  = "+" if delta >= 0 else ""
    print("| " + r['config'] +
          " | " + r['parameters'] +
          " | " + r['nn_dice'] +
          " | " + r['ref_dice'] +
          " | " + sign + str(round(delta,4)) + " |")

print()

# ─────────────────────────────────────────────────────────────
# REGENERATE PLOTS
# ─────────────────────────────────────────────────────────────
config_names = [r['config'].replace('_', '\n') for r in results]
nn_dices     = [float(r['nn_dice'])  for r in results]
ref_dices    = [float(r['ref_dice']) for r in results]
deltas       = [float(r['delta'])    for r in results]
params       = [int(r['parameters']) for r in results]
x            = np.arange(len(config_names))
width        = 0.35

# Plot 1: Dice Comparison
fig, ax = plt.subplots(figsize=(14, 7))
bars1 = ax.bar(x - width/2, nn_dices,  width,
               label='nnU-Net',  color='steelblue',  alpha=0.85)
bars2 = ax.bar(x + width/2, ref_dices, width,
               label='Refined',  color='darkorange', alpha=0.85)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.001,
            str(round(bar.get_height(), 4)),
            ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.001,
            str(round(bar.get_height(), 4)),
            ha='center', va='bottom', fontsize=9)

ax.set_xlabel('Configuration',   fontsize=12)
ax.set_ylabel('Mean Dice Score',  fontsize=12)
ax.set_title('Ablation Study — Dice Score Comparison',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(config_names, fontsize=9)
ax.set_ylim(0.50, 0.60)
ax.legend(fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
p1 = os.path.join(OUTPUT_DIR, "ablation_dice.png")
plt.savefig(p1, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p1)

# Plot 2: Delta per config
fig, ax = plt.subplots(figsize=(14, 6))
colors = ['green' if d > 0 else 'red' for d in deltas]
bars   = ax.bar(x, deltas, color=colors,
                alpha=0.85, edgecolor='black', linewidth=0.5)

for bar, d in zip(bars, deltas):
    sign = "+" if d >= 0 else ""
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + (0.0001 if d >= 0 else -0.0003),
            sign + str(round(d, 4)),
            ha='center',
            va='bottom' if d >= 0 else 'top',
            fontsize=10, fontweight='bold')

ax.axhline(y=0, color='black', linewidth=1.0)
ax.set_xlabel('Configuration',              fontsize=12)
ax.set_ylabel('Delta Dice (Refined - nnUNet)', fontsize=12)
ax.set_title('Ablation Study — Per-Configuration Improvement',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(config_names, fontsize=9)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
p2 = os.path.join(OUTPUT_DIR, "ablation_delta.png")
plt.savefig(p2, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p2)

# Plot 3: Parameters vs Performance
fig, ax = plt.subplots(figsize=(10, 7))
colors3 = ['#2196F3', '#2196F3', '#FF9800', '#FF9800', '#4CAF50']
for i, (p, d, n) in enumerate(zip(params, ref_dices, config_names)):
    ax.scatter(p, d, c=colors3[i], s=300,
               zorder=5, edgecolors='black')
    ax.annotate(n, (p, d),
                textcoords="offset points",
                xytext=(8, 5), fontsize=8)

ax.set_xlabel('Number of Parameters (log scale)', fontsize=12)
ax.set_ylabel('Mean Refined Dice Score',           fontsize=12)
ax.set_title('Model Complexity vs Performance',
             fontsize=14, fontweight='bold')
ax.set_xscale('log')
ax.grid(linestyle='--', alpha=0.4)
plt.tight_layout()
p3 = os.path.join(OUTPUT_DIR, "ablation_complexity.png")
plt.savefig(p3, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p3)

print()
print("=" * 70)
print("ALL DONE!")
print("=" * 70)