# interactive_tool.py
# Interactive Segmentation Tool
# Combines automatic nnUNet + ML refinement
# + user click-based correction
# ─────────────────────────────────────────────

import os
import sys
import numpy as np
import nibabel as nib
import torch
import matplotlib
matplotlib.use('TkAgg')  # Interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button, RadioButtons, Slider
from scipy import ndimage
from scipy.ndimage import binary_fill_holes

from models.attention_unet import AttentionUNet
from metrics import dice_score

print("INTERACTIVE SEGMENTATION TOOL")
print("=" * 50)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATA_DIR    = "D:/nnUNet/refinement_project/dataset_v2"
PRED_DIR    = "D:/nnUNet/predict_output_v2"
RUNS_DIR    = "D:/nnUNet/refinement_project/runs_best"
OUTPUT_DIR  = "D:/nnUNet/refinement_project/results/interactive"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: " + str(device))

# Find best model
all_runs = sorted(os.listdir(RUNS_DIR))
model_path = None
for run in reversed(all_runs):
    for fold in ['fold_1', 'fold_2', 'fold_3',
                 'fold_4', 'fold_5']:
        candidate = os.path.join(
            RUNS_DIR, run, fold, "best_model.pth"
        )
        if os.path.exists(candidate):
            model_path = candidate
            break
    if model_path:
        break

print("Model: " + str(model_path))

model = AttentionUNet(in_channels=2, base_features=16).to(device)
if model_path and os.path.exists(model_path):
    model.load_state_dict(
        torch.load(model_path, map_location=device,
                   weights_only=True)
    )
    model.eval()
    print("Model loaded!")
else:
    print("WARNING: No model found!")

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def normalize_image(img):
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    return (img - p1) / (p99 - p1 + 1e-8)

def run_refinement(img_norm, pred):
    """Run ML refinement on full volume."""
    refined = np.zeros_like(pred)
    model.eval()
    with torch.no_grad():
        for z in range(img_norm.shape[2]):
            inp   = np.stack(
                [img_norm[:,:,z], pred[:,:,z]], axis=0
            )
            inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
            out   = model(inp_t)
            prob  = torch.sigmoid(out)
            refined[:,:,z] = prob.squeeze().cpu().numpy()
    return (refined > 0.5).astype(np.uint8)

def flood_fill_add(mask, img, y, x, z, tolerance=0.15):
    """Add region by flood fill from clicked point."""
    seed_val  = img[x, y, z]
    diff      = np.abs(img[:, :, z] - seed_val)
    region    = diff < tolerance
    labeled, _ = ndimage.label(region)
    seed_label = labeled[x, y]
    if seed_label > 0:
        new_region = (labeled == seed_label)
        mask[:, :, z] = np.maximum(
            mask[:, :, z], new_region
        ).astype(np.uint8)
    return mask

def remove_component(mask, y, x, z):
    """Remove connected component at clicked point."""
    labeled, _ = ndimage.label(mask[:, :, z])
    label_at   = labeled[x, y]
    if label_at > 0:
        mask[:, :, z][labeled == label_at] = 0
    return mask

# ─────────────────────────────────────────────
# INTERACTIVE TOOL CLASS
# ─────────────────────────────────────────────
class InteractiveSegTool:
    def __init__(self, case_name):
        self.case_name = case_name
        self.load_data()
        self.setup_ui()

    def load_data(self):
        """Load all volumes for this case."""
        print("Loading: " + self.case_name)

        img_path  = os.path.join(
            DATA_DIR, "images", self.case_name)
        pred_path = os.path.join(
            PRED_DIR, self.case_name)
        gt_path   = os.path.join(
            DATA_DIR, "labels", self.case_name)

        # Load image
        img_nii    = nib.load(img_path)
        self.img   = img_nii.get_fdata().astype(np.float32)
        self.affine = img_nii.affine
        self.img_norm = normalize_image(self.img.copy())

        # Load nnUNet prediction
        if os.path.exists(pred_path):
            self.nnunet = nib.load(pred_path).get_fdata().astype(np.uint8)
        else:
            self.nnunet = np.zeros_like(self.img, dtype=np.uint8)
            print("WARNING: No nnUNet prediction found!")

        # Load ground truth if available
        if os.path.exists(gt_path):
            self.gt = nib.load(gt_path).get_fdata().astype(np.uint8)
        else:
            self.gt = None

        # Run ML refinement
        print("Running ML refinement...")
        self.refined = run_refinement(
            self.img_norm, self.nnunet.astype(np.float32)
        )

        # Interactive mask starts as refined
        self.interactive = self.refined.copy()
        self.history     = [self.interactive.copy()]

        # Find best slice
        if self.gt is not None:
            counts = [np.sum(self.gt[:,:,z]>0)
                      for z in range(self.gt.shape[2])]
        else:
            counts = [np.sum(self.refined[:,:,z]>0)
                      for z in range(self.refined.shape[2])]

        self.current_z = int(np.argmax(counts))
        self.n_slices  = self.img.shape[2]
        self.mode      = 'view'

        print("Data loaded! Slices: " + str(self.n_slices))

    def setup_ui(self):
        """Create the interactive UI."""
        self.fig = plt.figure(
            figsize=(18, 10),
            facecolor='#1a1a2e'
        )
        self.fig.canvas.manager.set_window_title(
            'Interactive Kidney Segmentation Tool'
        )

        # Main display axes
        self.ax1 = self.fig.add_axes([0.02, 0.15, 0.22, 0.75])
        self.ax2 = self.fig.add_axes([0.26, 0.15, 0.22, 0.75])
        self.ax3 = self.fig.add_axes([0.50, 0.15, 0.22, 0.75])
        self.ax4 = self.fig.add_axes([0.74, 0.15, 0.22, 0.75])

        # Mode radio buttons
        ax_radio = self.fig.add_axes(
            [0.02, 0.02, 0.15, 0.10],
            facecolor='#16213e'
        )
        self.radio = RadioButtons(
            ax_radio,
            ['View', 'Add', 'Remove'],
            activecolor='lime'
        )
        self.radio.on_clicked(self.on_mode_change)

        # Slice slider
        ax_slider = self.fig.add_axes(
            [0.25, 0.04, 0.40, 0.03],
            facecolor='#16213e'
        )
        self.slider = Slider(
            ax_slider, 'Slice',
            0, self.n_slices - 1,
            valinit=self.current_z,
            valstep=1,
            color='steelblue'
        )
        self.slider.on_changed(self.on_slice_change)

        # Buttons
        ax_undo = self.fig.add_axes([0.68, 0.02, 0.07, 0.06])
        ax_fill = self.fig.add_axes([0.76, 0.02, 0.07, 0.06])
        ax_save = self.fig.add_axes([0.84, 0.02, 0.07, 0.06])
        ax_prev = self.fig.add_axes([0.20, 0.02, 0.04, 0.06])
        ax_next = self.fig.add_axes([0.25, 0.02, 0.04, 0.06])

        self.btn_undo = Button(
            ax_undo, 'Undo',
            color='#16213e', hovercolor='#e94560'
        )
        self.btn_fill = Button(
            ax_fill, 'Fill Holes',
            color='#16213e', hovercolor='#0f3460'
        )
        self.btn_save = Button(
            ax_save, 'SAVE',
            color='#4CAF50', hovercolor='#45a049'
        )
        self.btn_prev = Button(
            ax_prev, '<',
            color='#16213e', hovercolor='#0f3460'
        )
        self.btn_next = Button(
            ax_next, '>',
            color='#16213e', hovercolor='#0f3460'
        )

        self.btn_undo.on_clicked(self.undo)
        self.btn_fill.on_clicked(self.fill_holes)
        self.btn_save.on_clicked(self.save_result)
        self.btn_prev.on_clicked(self.prev_slice)
        self.btn_next.on_clicked(self.next_slice)

        # Connect click events
        self.fig.canvas.mpl_connect(
            'button_press_event', self.on_click
        )

        self.update_display()
        plt.show()

    def get_slice(self, volume, z):
        """Get normalized display slice."""
        return volume[:, :, z].T

    def draw_overlay(self, ax, img_s, mask, color, alpha=0.45):
        """Draw colored mask overlay."""
        rgba = np.zeros((*mask.shape, 4))
        if color == 'cyan':
            rgba[:,:,0]=0; rgba[:,:,1]=1; rgba[:,:,2]=1
        elif color == 'orange':
            rgba[:,:,0]=1; rgba[:,:,1]=0.5; rgba[:,:,2]=0
        elif color == 'lime':
            rgba[:,:,0]=0; rgba[:,:,1]=1; rgba[:,:,2]=0
        elif color == 'yellow':
            rgba[:,:,0]=1; rgba[:,:,1]=1; rgba[:,:,2]=0
        rgba[:,:,3] = (mask > 0) * alpha
        ax.imshow(rgba, origin='upper')

        # Contour
        try:
            from skimage import measure
            if mask.sum() > 0:
                for c in measure.find_contours(
                    (mask > 0).astype(float), 0.5
                ):
                    ax.plot(c[:,1], c[:,0],
                            color=color, linewidth=1.5)
        except Exception:
            pass

    def update_display(self):
        """Update all 4 panels."""
        z = self.current_z

        img_s      = self.get_slice(self.img_norm,    z)
        nn_s       = self.get_slice(self.nnunet,      z)
        ref_s      = self.get_slice(self.refined,     z)
        inter_s    = self.get_slice(self.interactive, z)

        # Compute Dice scores
        if self.gt is not None:
            gt_s   = self.get_slice(self.gt, z)
            d_nn   = dice_score(nn_s,    gt_s)
            d_ref  = dice_score(ref_s,   gt_s)
            d_inter = dice_score(inter_s, gt_s)
            score_text = True
        else:
            score_text = False

        for ax in [self.ax1, self.ax2,
                   self.ax3, self.ax4]:
            ax.clear()
            ax.set_facecolor('black')

        # Panel 1: MRI only
        self.ax1.imshow(img_s, cmap='gray', origin='upper')
        self.ax1.set_title(
            'MRI (T1w)\nSlice ' + str(z) + '/' +
            str(self.n_slices-1),
            color='white', fontsize=10, fontweight='bold'
        )
        self.ax1.axis('off')

        # Panel 2: nnUNet
        self.ax2.imshow(img_s, cmap='gray', origin='upper')
        self.draw_overlay(self.ax2, img_s, nn_s, 'cyan')
        title2 = 'nnU-Net (Auto)'
        if score_text:
            title2 += '\nDice=' + str(round(d_nn,4))
        self.ax2.set_title(
            title2, color='cyan',
            fontsize=10, fontweight='bold'
        )
        self.ax2.axis('off')

        # Panel 3: ML Refined
        self.ax3.imshow(img_s, cmap='gray', origin='upper')
        self.draw_overlay(self.ax3, img_s, ref_s, 'orange')
        title3 = 'ML Refined (Auto)'
        if score_text:
            title3 += '\nDice=' + str(round(d_ref,4))
        self.ax3.set_title(
            title3, color='orange',
            fontsize=10, fontweight='bold'
        )
        self.ax3.axis('off')

        # Panel 4: Interactive
        self.ax4.imshow(img_s, cmap='gray', origin='upper')
        self.draw_overlay(self.ax4, img_s, inter_s, 'lime')
        title4 = 'Interactive [' + self.mode.upper() + ']'
        if score_text:
            title4 += '\nDice=' + str(round(d_inter,4))
        self.ax4.set_title(
            title4, color='lime',
            fontsize=10, fontweight='bold'
        )
        self.ax4.axis('off')

        # Overall Dice in title
        if score_text and self.gt is not None:
            gt_vol    = self.gt.astype(np.float32)
            d_nn_vol  = dice_score(
                self.nnunet.astype(np.float32), gt_vol
            )
            d_ref_vol = dice_score(
                self.refined.astype(np.float32), gt_vol
            )
            d_int_vol = dice_score(
                self.interactive.astype(np.float32), gt_vol
            )
            title = (
                'Interactive Kidney Segmentation  |  ' +
                'nnUNet=' + str(round(d_nn_vol,4)) +
                '  Refined=' + str(round(d_ref_vol,4)) +
                '  Interactive=' + str(round(d_int_vol,4))
            )
        else:
            title = 'Interactive Kidney Segmentation Tool'

        self.fig.suptitle(
            title, color='white',
            fontsize=12, fontweight='bold', y=0.98
        )

        # Instructions
        self.fig.text(
            0.5, 0.01,
            'LEFT click on Panel 4 = Add/Remove  |  '
            'Mode: ' + self.mode.upper() + '  |  '
            'Slice: ' + str(z),
            ha='center', color='gray', fontsize=9
        )

        self.fig.canvas.draw()

    def on_click(self, event):
        """Handle mouse clicks on Panel 4."""
        if event.inaxes != self.ax4:
            return
        if event.xdata is None or event.ydata is None:
            return
        if self.mode == 'view':
            return

        x = int(round(event.ydata))
        y = int(round(event.xdata))
        z = self.current_z

        # Bounds check
        h, w = self.interactive.shape[0], self.interactive.shape[1]
        if x < 0 or x >= h or y < 0 or y >= w:
            return

        print("Click: mode=" + self.mode +
              " x=" + str(x) + " y=" + str(y) +
              " z=" + str(z))

        if self.mode == 'add':
            self.interactive = flood_fill_add(
                self.interactive.copy(),
                self.img_norm, y, x, z,
                tolerance=0.20
            )
        elif self.mode == 'remove':
            self.interactive = remove_component(
                self.interactive.copy(), y, x, z
            )

        self.history.append(self.interactive.copy())
        self.update_display()

    def on_mode_change(self, label):
        """Change interaction mode."""
        self.mode = label.lower()
        print("Mode: " + self.mode)
        self.update_display()

    def on_slice_change(self, val):
        """Handle slice slider change."""
        self.current_z = int(self.slider.val)
        self.update_display()

    def prev_slice(self, event):
        """Go to previous slice."""
        if self.current_z > 0:
            self.current_z -= 1
            self.slider.set_val(self.current_z)

    def next_slice(self, event):
        """Go to next slice."""
        if self.current_z < self.n_slices - 1:
            self.current_z += 1
            self.slider.set_val(self.current_z)

    def undo(self, event):
        """Undo last action."""
        if len(self.history) > 1:
            self.history.pop()
            self.interactive = self.history[-1].copy()
            print("Undo!")
            self.update_display()

    def fill_holes(self, event):
        """Fill holes in current slice."""
        z = self.current_z
        self.interactive[:,:,z] = binary_fill_holes(
            self.interactive[:,:,z]
        ).astype(np.uint8)
        self.history.append(self.interactive.copy())
        print("Holes filled on slice " + str(z))
        self.update_display()

    def save_result(self, event):
        """Save interactive result and show metrics."""
        case_id = self.case_name.replace('.nii.gz', '')
        out_path = os.path.join(
            OUTPUT_DIR,
            case_id + '_interactive.nii.gz'
        )

        nib.save(
            nib.Nifti1Image(
                self.interactive.astype(np.uint8),
                self.affine
            ),
            out_path
        )
        print("Saved: " + out_path)

        # Print final metrics
        if self.gt is not None:
            gt  = self.gt.astype(np.float32)
            d1  = dice_score(self.nnunet.astype(np.float32), gt)
            d2  = dice_score(self.refined.astype(np.float32), gt)
            d3  = dice_score(self.interactive.astype(np.float32), gt)

            print()
            print("=" * 50)
            print("FINAL METRICS:")
            print("  nnUNet Dice      : " + str(round(d1,4)))
            print("  ML Refined Dice  : " + str(round(d2,4)) +
                  " (" + ("+" if d2>d1 else "") +
                  str(round(d2-d1,4)) + ")")
            print("  Interactive Dice : " + str(round(d3,4)) +
                  " (" + ("+" if d3>d1 else "") +
                  str(round(d3-d1,4)) + ")")
            print("=" * 50)

        self.fig.suptitle(
            "SAVED: " + out_path,
            color='lime', fontsize=11,
            fontweight='bold', y=0.98
        )
        self.fig.canvas.draw()

# ─────────────────────────────────────────────
# MAIN — Select case and run tool
# ─────────────────────────────────────────────
if __name__ == "__main__":

    # Get available cases
    cases = sorted([
        f for f in os.listdir(
            os.path.join(DATA_DIR, "images")
        )
        if f.endswith('.nii.gz')
    ])

    print()
    print("Available cases:")
    for i, c in enumerate(cases[:20]):
        print("  " + str(i) + ": " + c)
    print("  ...")
    print("  Total: " + str(len(cases)) + " cases")
    print()

    # Default to best improvement case
    # case_0025 had biggest improvement
    default_case = "case_0025.nii.gz"
    if default_case not in cases:
        default_case = cases[0]

    print("Loading case: " + default_case)
    print("(Edit 'default_case' in code to change)")
    print()

    tool = InteractiveSegTool(default_case)