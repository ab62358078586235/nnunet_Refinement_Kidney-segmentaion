# test_normality.py
import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv(
    r"D:\nnUNet\refinement_project"
    r"\results\final_evaluation\final_results.csv")

print("NORMALITY TESTS")
print("="*50)
print("\nShapiro-Wilk Test:")
print("(p < 0.05 = NOT normal distribution)")
print("-"*50)

# Test nnUNet Dice
stat, p = stats.shapiro(df['dice_nn'])
print(f"nnUNet Dice:   W={stat:.4f}, p={p:.6f}")
normal_nn = "Normal ✅" if p > 0.05 else "NOT Normal ❌"
print(f"  → {normal_nn}")

# Test Refined Dice
stat, p = stats.shapiro(df['dice_ref'])
print(f"Refined Dice:  W={stat:.4f}, p={p:.6f}")
normal_ref = "Normal ✅" if p > 0.05 else "NOT Normal ❌"
print(f"  → {normal_ref}")

# Test HD95 nnUNet
stat, p = stats.shapiro(df['hd_nn'])
print(f"nnUNet HD95:   W={stat:.4f}, p={p:.6f}")
normal_hd = "Normal ✅" if p > 0.05 else "NOT Normal ❌"
print(f"  → {normal_hd}")

# Test HD95 Refined
stat, p = stats.shapiro(df['hd_ref'])
print(f"Refined HD95:  W={stat:.4f}, p={p:.6f}")
normal_hd2 = "Normal ✅" if p > 0.05 else "NOT Normal ❌"
print(f"  → {normal_hd2}")

print("\n" + "="*50)
print("WILCOXON TESTS (with Bonferroni correction)")
print("="*50)

# We have 2 comparisons (Dice + HD95)
# Bonferroni correction: divide alpha by 2
alpha_corrected = 0.05 / 2
print(f"Original alpha:   0.05")
print(f"Tests performed:  2 (Dice + HD95)")
print(f"Corrected alpha:  {alpha_corrected}")
print()

# Dice test
stat, p = stats.wilcoxon(
    df['dice_nn'], df['dice_ref'])
sig = "SIGNIFICANT ✅" if p < alpha_corrected \
      else "NOT significant ❌"
print(f"Dice Wilcoxon:")
print(f"  p = {p:.8f}")
print(f"  {sig}")

# HD95 test
stat, p = stats.wilcoxon(
    df['hd_nn'], df['hd_ref'])
sig = "SIGNIFICANT ✅" if p < alpha_corrected \
      else "NOT significant ❌"
print(f"\nHD95 Wilcoxon:")
print(f"  p = {p:.8f}")
print(f"  {sig}")

print("\n" + "="*50)
print("Done! Use these results in thesis.")