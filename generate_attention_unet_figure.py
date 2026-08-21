# generate_attention_unet_figure.py
# Generates Attention U-Net architecture diagram for Figure 3.4
# Run: python generate_attention_unet_figure.py

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

fig, ax = plt.subplots(1, 1, figsize=(18, 10))
ax.set_xlim(0, 18)
ax.set_ylim(0, 10)
ax.axis('off')
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# ---- Colors ----------------------------------------------
col_encoder  = '#cce0f5'   # light blue
col_decoder  = '#fde8d0'   # light orange
col_bottleneck = '#e8d0f0' # light purple
col_input    = '#dce8f5'   # input
col_output   = '#d5ead5'   # light green
col_attention = '#fff3cd'  # light yellow
col_skip     = '#f5f5f5'   # light grey

border_enc   = '#2878c0'
border_dec   = '#d07020'
border_bot   = '#7030a0'
border_inp   = '#7bafd4'
border_out   = '#3a8a3a'
border_att   = '#c8a000'

# ---- Helper functions ------------------------------------
def box(ax, x, y, w, h, fc, ec, text,
        fontsize=11, bold=False):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.1",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
        zorder=2
    )
    ax.add_patch(patch)
    fw = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2,
            text,
            ha='center', va='center',
            fontsize=fontsize,
            fontweight=fw,
            color='#1a1a1a',
            zorder=3,
            linespacing=1.4)

def arrow_right(ax, x1, x2, y, color='#555555'):
    ax.annotate('',
                xy=(x2, y),
                xytext=(x1, y),
                arrowprops=dict(
                    arrowstyle='->,head_width=0.25,head_length=0.15',
                    color=color, lw=1.8),
                zorder=4)

def arrow_down(ax, x, y1, y2, color='#555555'):
    ax.annotate('',
                xy=(x, y2),
                xytext=(x, y1),
                arrowprops=dict(
                    arrowstyle='->,head_width=0.25,head_length=0.15',
                    color=color, lw=1.8),
                zorder=4)

def arrow_up(ax, x, y1, y2, color='#555555'):
    ax.annotate('',
                xy=(x, y2),
                xytext=(x, y1),
                arrowprops=dict(
                    arrowstyle='->,head_width=0.25,head_length=0.15',
                    color=color, lw=1.8),
                zorder=4)

def dashed_arrow(ax, x1, y1, x2, y2,
                 color='#888888'):
    ax.annotate('',
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle='->,head_width=0.25,head_length=0.15',
                    color=color,
                    lw=1.5,
                    linestyle='dashed'),
                zorder=4)

# ---- INPUT boxes -----------------------------------------
# MRI Input
box(ax, 0.2, 7.8, 2.2, 0.9,
    col_input, border_inp,
    'MRI Slice\n256×256', 11, True)

# nnUNet Input
box(ax, 0.2, 6.6, 2.2, 0.9,
    col_input, border_inp,
    'nnU-Net Pred\n256×256', 11, True)

# Concat label
box(ax, 0.2, 5.5, 2.2, 0.7,
    '#eeeeee', '#999999',
    'Concat\n2 channels', 10)

# Arrows from inputs to concat
arrow_down(ax, 1.3, 7.8, 6.2, '#555555')
arrow_down(ax, 1.3, 6.6, 6.2, '#555555')

# ---- ENCODER levels --------------------------------------
# Level 1
box(ax, 3.0, 7.5, 2.2, 1.0,
    col_encoder, border_enc,
    'Encoder L1\n32 filters\n256×256', 10)

# Level 2
box(ax, 3.0, 5.8, 2.2, 1.0,
    col_encoder, border_enc,
    'Encoder L2\n64 filters\n128×128', 10)

# Level 3
box(ax, 3.0, 4.1, 2.2, 1.0,
    col_encoder, border_enc,
    'Encoder L3\n128 filters\n64×64', 10)

# Level 4
box(ax, 3.0, 2.4, 2.2, 1.0,
    col_encoder, border_enc,
    'Encoder L4\n256 filters\n32×32', 10)

# Arrows down encoder
arrow_right(ax, 2.4, 3.0, 8.0, border_enc)
arrow_down(ax, 4.1, 7.5, 6.8, border_enc)
arrow_down(ax, 4.1, 5.8, 5.1, border_enc)
arrow_down(ax, 4.1, 4.1, 3.4, border_enc)

# ---- BOTTLENECK ------------------------------------------
box(ax, 3.0, 0.8, 2.2, 1.1,
    col_bottleneck, border_bot,
    'Bottleneck\n512 filters\n16×16', 11, True)

arrow_down(ax, 4.1, 2.4, 1.9, border_bot)

# ---- DECODER levels --------------------------------------
# Level 4
box(ax, 8.5, 2.4, 2.2, 1.0,
    col_decoder, border_dec,
    'Decoder L4\n256 filters\n32×32', 10)

# Level 3
box(ax, 8.5, 4.1, 2.2, 1.0,
    col_decoder, border_dec,
    'Decoder L3\n128 filters\n64×64', 10)

# Level 2
box(ax, 8.5, 5.8, 2.2, 1.0,
    col_decoder, border_dec,
    'Decoder L2\n64 filters\n128×128', 10)

# Level 1
box(ax, 8.5, 7.5, 2.2, 1.0,
    col_decoder, border_dec,
    'Decoder L1\n32 filters\n256×256', 10)

# Arrows up decoder
arrow_up(ax, 9.6, 1.9, 2.4, border_dec)
arrow_up(ax, 9.6, 3.4, 4.1, border_dec)
arrow_up(ax, 9.6, 5.1, 5.8, border_dec)
arrow_up(ax, 9.6, 6.8, 7.5, border_dec)

# ---- ATTENTION GATES -------------------------------------
# Gate 4
box(ax, 6.0, 2.55, 1.8, 0.7,
    col_attention, border_att,
    'Attention\nGate L4', 9)

# Gate 3
box(ax, 6.0, 4.25, 1.8, 0.7,
    col_attention, border_att,
    'Attention\nGate L3', 9)

# Gate 2
box(ax, 6.0, 5.95, 1.8, 0.7,
    col_attention, border_att,
    'Attention\nGate L2', 9)

# Gate 1
box(ax, 6.0, 7.65, 1.8, 0.7,
    col_attention, border_att,
    'Attention\nGate L1', 9)

# Skip connection arrows (encoder → attention gate)
dashed_arrow(ax, 5.2, 2.90, 6.0, 2.90, '#c8a000')
dashed_arrow(ax, 5.2, 4.60, 6.0, 4.60, '#c8a000')
dashed_arrow(ax, 5.2, 6.30, 6.0, 6.30, '#c8a000')
dashed_arrow(ax, 5.2, 8.00, 6.0, 8.00, '#c8a000')

# Attention gate → decoder arrows
arrow_right(ax, 7.8, 8.5, 2.90, border_att)
arrow_right(ax, 7.8, 8.5, 4.60, border_att)
arrow_right(ax, 7.8, 8.5, 6.30, border_att)
arrow_right(ax, 7.8, 8.5, 8.00, border_att)

# Decoder → attention gate gating signal arrows
dashed_arrow(ax, 9.6, 2.4, 7.8, 2.75, '#d07020')
dashed_arrow(ax, 9.6, 4.1, 7.8, 4.45, '#d07020')
dashed_arrow(ax, 9.6, 5.8, 7.8, 6.15, '#d07020')
dashed_arrow(ax, 9.6, 7.5, 7.8, 7.85, '#d07020')

# ---- OUTPUT ----------------------------------------------
box(ax, 11.5, 7.5, 2.2, 1.0,
    col_output, border_out,
    'Output\n1×256×256\nProbability', 10)

arrow_right(ax, 10.7, 11.5, 8.0, border_out)

# Sigmoid label
ax.text(11.1, 8.25,
        'sigmoid',
        ha='center', fontsize=9,
        color='#3a8a3a', style='italic')

# Final binary mask
box(ax, 14.2, 7.5, 2.2, 1.0,
    col_output, border_out,
    'Binary Mask\n0.5 threshold\n256×256', 10)

arrow_right(ax, 13.7, 14.2, 8.0, border_out)

# ---- TITLE -----------------------------------------------
ax.text(9.0, 9.65,
        'Dual-Input Attention U-Net Refinement Architecture',
        ha='center', va='center',
        fontsize=16, fontweight='bold',
        color='#1a1a1a', zorder=5)

ax.plot([0.2, 17.8], [9.35, 9.35],
        color='#cccccc', linewidth=0.8)

# ---- LEGEND ----------------------------------------------
legend_x = 13.0
legend_y = 5.5

ax.text(legend_x, 5.3,
        'Legend:',
        fontsize=11, fontweight='bold',
        color='#1a1a1a')

items = [
    (col_encoder,   border_enc,   'Encoder block'),
    (col_decoder,   border_dec,   'Decoder block'),
    (col_bottleneck,border_bot,   'Bottleneck'),
    (col_attention, border_att,   'Attention gate'),
    (col_input,     border_inp,   'Input'),
    (col_output,    border_out,   'Output'),
]

for i, (fc, ec, label) in enumerate(items):
    yy = 4.8 - i * 0.55
    rect = FancyBboxPatch(
        (legend_x, yy), 0.5, 0.38,
        boxstyle="round,pad=0.05",
        facecolor=fc, edgecolor=ec,
        linewidth=1.5, zorder=3)
    ax.add_patch(rect)
    ax.text(legend_x + 0.65, yy + 0.19,
            label,
            fontsize=10, va='center',
            color='#1a1a1a')

# Dashed line legend
ax.plot([legend_x, legend_x + 0.5],
        [1.5, 1.5],
        color='#c8a000', lw=1.5,
        linestyle='dashed', zorder=3)
ax.text(legend_x + 0.65, 1.5,
        'Skip connection',
        fontsize=10, va='center',
        color='#1a1a1a')

ax.plot([legend_x, legend_x + 0.5],
        [0.95, 0.95],
        color='#d07020', lw=1.5,
        linestyle='dashed', zorder=3)
ax.text(legend_x + 0.65, 0.95,
        'Gating signal',
        fontsize=10, va='center',
        color='#1a1a1a')

# ---- Save ------------------------------------------------
output_path = (r"D:\nnUNet\refinement_project"
               r"\results\figure_3_4_architecture.png")

plt.tight_layout(pad=0.3)
plt.savefig(output_path,
            dpi=300,
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none')
plt.close()

print(f"✅ Saved: {output_path}")