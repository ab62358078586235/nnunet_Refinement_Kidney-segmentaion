# generate_pipeline_figure.py
# Clean white background version for Google Docs
# Bigger text inside boxes
# Run: python generate_pipeline_figure.py

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

fig, ax = plt.subplots(1, 1, figsize=(20, 7))
ax.set_xlim(0, 20)
ax.set_ylim(0, 7)
ax.axis('off')
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# ---- Colors ----------------------------------------------
col_dicom        = '#dce8f5'
col_nn           = '#cce0f5'
col_ref          = '#fde8d0'
col_inter        = '#d5ead5'
col_border_dicom = '#7bafd4'
col_border_nn    = '#2878c0'
col_border_ref   = '#d07020'
col_border_inter = '#3a8a3a'

# ---- Draw box function -----------------------------------
def draw_box(ax, x, y, w, h,
             facecolor, edgecolor,
             line1, line2, line3, line4):

    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=2.5,
        zorder=2
    )
    ax.add_patch(box)

    # Line 1 — main title (biggest)
    ax.text(x + w/2, y + h - 0.55,
            line1,
            ha='center', va='center',
            fontsize=16, fontweight='bold',
            color='#1a1a1a', zorder=3)

    # Divider line
    ax.plot([x + 0.2, x + w - 0.2],
            [y + h - 0.95, y + h - 0.95],
            color=edgecolor, linewidth=1.0,
            zorder=3, alpha=0.5)

    # Line 2 — subtitle
    ax.text(x + w/2, y + h - 1.45,
            line2,
            ha='center', va='center',
            fontsize=14,
            color='#222222', zorder=3)

    # Line 3 — description
    ax.text(x + w/2, y + h - 2.15,
            line3,
            ha='center', va='center',
            fontsize=13,
            color='#444444', zorder=3,
            style='italic',
            linespacing=1.5)

    # Line 4 — Dice score at bottom
    ax.text(x + w/2, y + 0.45,
            line4,
            ha='center', va='center',
            fontsize=14, fontweight='bold',
            color=edgecolor, zorder=3)

# ---- Box dimensions --------------------------------------
bw  = 4.0
bh  = 5.0
by  = 0.8
gap = 0.5

x1 = 0.3
x2 = x1 + bw + gap
x3 = x2 + bw + gap
x4 = x3 + bw + gap

# ---- Draw 4 boxes ----------------------------------------

# Box 1 — DICOM Input
draw_box(ax,
         x=x1, y=by, w=bw, h=bh,
         facecolor=col_dicom,
         edgecolor=col_border_dicom,
         line1='DICOM Input',
         line2='T1w Coronal MRI',
         line3='256 × 256 × 17 voxels\n1.5 × 1.5 × 5.5 mm',
         line4='Raw Input')

# Box 2 — nnU-Net
draw_box(ax,
         x=x2, y=by, w=bw, h=bh,
         facecolor=col_nn,
         edgecolor=col_border_nn,
         line1='Stage 1: nnU-Net',
         line2='3D Full Resolution',
         line3='Automatic segmentation\nno manual configuration',
         line4='Dice: 0.4256 ± 0.124')

# Box 3 — Refinement
draw_box(ax,
         x=x3, y=by, w=bw, h=bh,
         facecolor=col_ref,
         edgecolor=col_border_ref,
         line1='Stage 2: Refinement',
         line2='Attention U-Net',
         line3='Dual-input: MRI + pred\n1.97M parameters',
         line4='Dice: 0.8331 ± 0.015')

# Box 4 — Interactive
draw_box(ax,
         x=x4, y=by, w=bw, h=bh,
         facecolor=col_inter,
         edgecolor=col_border_inter,
         line1='Stage 3: Interactive',
         line2='PyQt5 Interface',
         line3='Brush correction\nReal-time Dice feedback',
         line4='Dice: ~0.95+')

# ---- Arrows ----------------------------------------------
arrow_y = by + bh / 2

def draw_arrow(ax, x1, x2, y, label):
    ax.annotate('',
                xy=(x2 - 0.05, y),
                xytext=(x1 + 0.05, y),
                arrowprops=dict(
                    arrowstyle='->,head_width=0.4,head_length=0.25',
                    color='#444444',
                    lw=2.5
                ),
                zorder=5)
    ax.text((x1 + x2) / 2, y + 0.35,
            label,
            ha='center', va='center',
            fontsize=12,
            color='#666666',
            style='italic',
            zorder=5)

draw_arrow(ax, x1 + bw, x2, arrow_y,
           'dcm2niix\nconversion')
draw_arrow(ax, x2 + bw, x3, arrow_y,
           'nnU-Net\nprediction')
draw_arrow(ax, x3 + bw, x4, arrow_y,
           'ML\nrefinement')

# ---- Main title ------------------------------------------
ax.text(10.1, 6.55,
        'Three-Stage Interactive Kidney Segmentation Pipeline',
        ha='center', va='center',
        fontsize=17, fontweight='bold',
        color='#1a1a1a', zorder=5)

# ---- Divider line ----------------------------------------
ax.plot([0.2, 19.8], [6.25, 6.25],
        color='#cccccc', linewidth=0.8,
        zorder=1)

# ---- Save ------------------------------------------------
output_path = (r"D:\nnUNet\refinement_project"
               r"\results\figure_3_3_pipeline.png")

plt.tight_layout(pad=0.5)
plt.savefig(output_path,
            dpi=300,
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none')
plt.close()

print(f"✅ Saved: {output_path}")
print("Open Google Docs and insert this image as Figure 3.3")