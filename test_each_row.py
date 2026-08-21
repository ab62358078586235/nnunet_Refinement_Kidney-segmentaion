# test_each_row.py
import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv(
    r"D:\nnUNet\refinement_project"
    r"\results\final_evaluation\final_results.csv")

print("STATISTICAL TESTS FOR EACH METRIC")
print("="*55)
print("Bonferroni corrected alpha = 0.05/2 = 0.025")
print("="*55)

# Dice test
stat, p = stats.wilcoxon(
    df['dice_nn'], df['dice_ref'])
print(f"\nMean Dice:")
print(f"  nnUNet:  {df['dice_nn'].mean():.4f}")
print(f"  Refined: {df['dice_ref'].mean():.4f}")
print(f"  Change:  {df['dice_ref'].mean()-df['dice_nn'].mean():+.4f}")
print(f"  p-value: {p:.2e}")

# HD95 test
stat, p = stats.wilcoxon(
    df['hd_nn'], df['hd_ref'])
print(f"\nMean HD95:")
print(f"  nnUNet:  {df['hd_nn'].mean():.2f}")
print(f"  Refined: {df['hd_ref'].mean():.2f}")
print(f"  Change:  {df['hd_ref'].mean()-df['hd_nn'].mean():+.2f}")
print(f"  p-value: {p:.2e}")

# Min Dice
print(f"\nMin Dice:")
print(f"  nnUNet:  {df['dice_nn'].min():.4f}")
print(f"  Refined: {df['dice_ref'].min():.4f}")
print(f"  Change:  {df['dice_ref'].min()-df['dice_nn'].min():+.4f}")

# Max Dice
print(f"\nMax Dice:")
print(f"  nnUNet:  {df['dice_nn'].max():.4f}")
print(f"  Refined: {df['dice_ref'].max():.4f}")
print(f"  Change:  {df['dice_ref'].max()-df['dice_nn'].max():+.4f}")

# Min HD95
print(f"\nMin HD95:")
print(f"  nnUNet:  {df['hd_nn'].min():.2f}")
print(f"  Refined: {df['hd_ref'].min():.2f}")
print(f"  Change:  {df['hd_ref'].min()-df['hd_nn'].min():+.2f}")

# Max HD95
print(f"\nMax HD95:")
print(f"  nnUNet:  {df['hd_nn'].max():.2f}")
print(f"  Refined: {df['hd_ref'].max():.2f}")
print(f"  Change:  {df['hd_ref'].max()-df['hd_nn'].max():+.2f}")

# Median Dice test
stat, p = stats.wilcoxon(
    df['dice_nn'], df['dice_ref'])
print(f"\nMedian Dice:")
print(f"  nnUNet:  {df['dice_nn'].median():.4f}")
print(f"  Refined: {df['dice_ref'].median():.4f}")
print(f"  Change:  {df['dice_ref'].median()-df['dice_nn'].median():+.4f}")
print(f"  p-value: {p:.2e} (same test as mean)")

print("\n" + "="*55)
print("Done!")