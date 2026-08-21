# calculate_real_stats.py
import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv(
    r"D:\nnUNet\refinement_project\results\final_evaluation\final_results.csv")

print("="*60)
print("REAL RESULTS FROM YOUR DATA")
print("="*60)

# Dice stats
print("\nDICE SIMILARITY COEFFICIENT:")
print(f"  nnUNet  mean: {df['dice_nn'].mean():.4f} +/- {df['dice_nn'].std():.4f}")
print(f"  Refined mean: {df['dice_ref'].mean():.4f} +/- {df['dice_ref'].std():.4f}")
print(f"  Delta:        {(df['dice_ref']-df['dice_nn']).mean():+.4f}")
print(f"  Min nnUNet:   {df['dice_nn'].min():.4f}")
print(f"  Max nnUNet:   {df['dice_nn'].max():.4f}")
print(f"  Min Refined:  {df['dice_ref'].min():.4f}")
print(f"  Max Refined:  {df['dice_ref'].max():.4f}")

# HD95 stats
print("\nHD95 (mm):")
print(f"  nnUNet  mean: {df['hd_nn'].mean():.2f}")
print(f"  Refined mean: {df['hd_ref'].mean():.2f}")
print(f"  Delta:        {(df['hd_ref']-df['hd_nn']).mean():+.2f}")
print(f"  Min nnUNet:   {df['hd_nn'].min():.2f}")
print(f"  Max nnUNet:   {df['hd_nn'].max():.2f}")
print(f"  Min Refined:  {df['hd_ref'].min():.2f}")
print(f"  Max Refined:  {df['hd_ref'].max():.2f}")

# Improved cases
imp_dice = df['improved_dice'].sum()
imp_hd   = df['improved_hd'].sum()
total    = len(df)
print(f"\nIMPROVED DICE: {imp_dice}/{total} ({imp_dice}%)")
print(f"IMPROVED HD95: {imp_hd}/{total} ({imp_hd}%)")
print(f"WORSENED DICE: {total-imp_dice}/{total} ({total-imp_dice}%)")
print(f"WORSENED HD95: {total-imp_hd}/{total} ({total-imp_hd}%)")

# Best and worst cases
print("\nTOP 5 BEST IMPROVED CASES (Dice):")
df['delta_dice'] = df['dice_ref'] - df['dice_nn']
top5 = df.nlargest(5, 'delta_dice')
for _, row in top5.iterrows():
    print(f"  {row['case']}: "
          f"nnUNet={row['dice_nn']:.4f} "
          f"Refined={row['dice_ref']:.4f} "
          f"Delta={row['delta_dice']:+.4f}")

print("\nTOP 5 WORST CASES (most degraded):")
bot5 = df.nsmallest(5, 'delta_dice')
for _, row in bot5.iterrows():
    print(f"  {row['case']}: "
          f"nnUNet={row['dice_nn']:.4f} "
          f"Refined={row['dice_ref']:.4f} "
          f"Delta={row['delta_dice']:+.4f}")

# Statistical test
stat, pval = stats.wilcoxon(
    df['dice_nn'], df['dice_ref'])
print(f"\nSTATISTICAL TEST:")
print(f"  Wilcoxon signed-rank test")
print(f"  Statistic: {stat:.4f}")
print(f"  p-value:   {pval:.6f}")
if pval < 0.001:
    print(f"  Result: HIGHLY SIGNIFICANT (p < 0.001) ***")
elif pval < 0.05:
    print(f"  Result: SIGNIFICANT (p < 0.05) *")
else:
    print(f"  Result: NOT significant")

print("\n" + "="*60)
print("Copy these numbers for your thesis!")
print("="*60)