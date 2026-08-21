# =============================================================================
# interactive_tool_v2.py
# Interactive Kidney Segmentation Tool
# Master Thesis — Medical Image Analysis
#
# Usage:
#   conda activate refine_model
#   cd D:\nnUNet\refinement_project
#   python interactive_tool_v2.py
#
# Optional CLI args:
#   --image    path to image .nii.gz
#   --pred     path to nnUNet prediction .nii.gz
#   --label    path to ground-truth label .nii.gz  (optional)
#   --model    path to best_model.pth              (optional)
# =============================================================================

import sys
import os
import glob
import copy
import argparse
import traceback

import numpy as np
import nibabel as nib

import torch
import torch.nn.functional as F

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QSlider, QSpinBox, QDoubleSpinBox, QComboBox, QFileDialog,
    QHBoxLayout, QVBoxLayout, QGridLayout, QGroupBox,
    QStatusBar, QMessageBox, QSizePolicy, QCheckBox, QScrollArea,
    QFrame, QSplitter,
)
from PyQt5.QtCore import Qt, QPoint, QSize, pyqtSignal, QThread, pyqtSlot
from PyQt5.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QFont, QCursor,
    QBrush,
)

# ---------------------------------------------------------------------------
# 0.  Optional: silence nibabel warnings
# ---------------------------------------------------------------------------
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1.  PATHS  — edit if needed
# ---------------------------------------------------------------------------
BASE_DIR      = r"D:\nnUNet\refinement_project"
IMAGE_DIR     = os.path.join(BASE_DIR, "dataset_v2", "images")
LABEL_DIR     = os.path.join(BASE_DIR, "dataset_v2", "labels_fixed")
PRED_DIR      = r"D:\nnUNet\predict_output_v2"
RUNS_DIR      = os.path.join(BASE_DIR, "runs_v3")
OUTPUT_DIR    = os.path.join(BASE_DIR, "interactive_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 2.  MODEL IMPORT  (graceful fallback if not importable)
# ---------------------------------------------------------------------------
MODEL_AVAILABLE = False
AttentionUNet   = None

try:
    sys.path.insert(0, BASE_DIR)
    from models.attention_unet import AttentionUNet as _AUNet
    AttentionUNet   = _AUNet
    MODEL_AVAILABLE = True
except Exception as e:
    print(f"[WARN] Could not import AttentionUNet: {e}")
    print("[WARN] Tool will run without ML refinement.")

# ---------------------------------------------------------------------------
# 3.  METRICS (graceful fallback)
# ---------------------------------------------------------------------------
try:
    from metrics import dice_score as _dice_fn
    def compute_dice(pred_bin, gt_bin):
        return float(_dice_fn(pred_bin, gt_bin))
except Exception:
    def compute_dice(pred_bin, gt_bin):
        pred_bin = pred_bin.astype(bool)
        gt_bin   = gt_bin.astype(bool)
        intersection = (pred_bin & gt_bin).sum()
        denom = pred_bin.sum() + gt_bin.sum()
        return (2.0 * intersection / denom) if denom > 0 else 1.0

# ---------------------------------------------------------------------------
# 4.  UTILITY FUNCTIONS
# ---------------------------------------------------------------------------

def find_best_model() -> str | None:
    """
    Search runs_best/fold_X/best_model.pth.
    Return path of most-recently modified .pth, or None.
    """
    pattern = os.path.join(RUNS_DIR, "**", "best_model.pth")
    candidates = glob.glob(pattern, recursive=True)
    if not candidates:
        pattern2 = os.path.join(RUNS_DIR, "**", "*.pth")
        candidates = glob.glob(pattern2, recursive=True)
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def load_nifti(path: str) -> tuple[np.ndarray, object]:
    """Load .nii.gz → float32 numpy (H, W, D), plus nibabel header."""
    img  = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    return data, img


def save_nifti(data: np.ndarray, ref_img, out_path: str):
    """Save numpy array as .nii.gz using reference affine/header."""
    new_img = nib.Nifti1Image(data.astype(np.uint8), ref_img.affine, ref_img.header)
    nib.save(new_img, out_path)
    print(f"[INFO] Saved → {out_path}")


def normalize_mri(vol: np.ndarray) -> np.ndarray:
    """Normalize MRI volume to [0, 1]."""
    vmin, vmax = vol.min(), vol.max()
    if vmax - vmin < 1e-6:
        return np.zeros_like(vol)
    return (vol - vmin) / (vmax - vmin)


def slice_to_qimage(mri_slice: np.ndarray,
                    mask_slice: np.ndarray | None = None,
                    gt_slice: np.ndarray | None   = None,
                    overlay_alpha: float          = 0.40) -> QImage:
    """
    Convert a 2-D float MRI slice [0,1] to an RGBA QImage.
    Optionally overlay mask (green) and ground-truth (yellow contour).
    """
    # ---- Rotate 90° clockwise for correct anatomical orientation --------
    mri_slice = np.rot90(mri_slice, k=1)
    if mask_slice is not None:
        mask_slice = np.rot90(mask_slice, k=1)
    if gt_slice is not None:
        gt_slice = np.rot90(gt_slice, k=1)
    # ---------------------------------------------------------------------

    h, w   = mri_slice.shape
    gray   = (mri_slice * 255).astype(np.uint8)
    rgba   = np.stack([gray, gray, gray, np.full((h, w), 255, np.uint8)], axis=-1)

    if mask_slice is not None:
        kidney = mask_slice.astype(bool)
        alpha_v = int(overlay_alpha * 255)
        rgba[kidney, 0] = np.clip(rgba[kidney, 0].astype(int) +  0,   0, 255).astype(np.uint8)
        rgba[kidney, 1] = np.clip(rgba[kidney, 1].astype(int) + 180,  0, 255).astype(np.uint8)
        rgba[kidney, 2] = np.clip(rgba[kidney, 2].astype(int) +  0,   0, 255).astype(np.uint8)

    if gt_slice is not None:
        from scipy.ndimage import binary_erosion
        gt_bool   = gt_slice.astype(bool)
        eroded    = binary_erosion(gt_bool, iterations=1)
        contour   = gt_bool & ~eroded
        rgba[contour, 0] = 255
        rgba[contour, 1] = 255
        rgba[contour, 2] =   0

    qimg = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888).copy()
    return qimg


# ---------------------------------------------------------------------------
# 5.  CANVAS WIDGET  — displays one panel, handles mouse painting
# ---------------------------------------------------------------------------

class MRICanvas(QLabel):
    """
    A single image panel that supports mouse-based painting.
    Emits paintOccurred(x_vox, y_vox, mode) when user paints.
    """
    paintOccurred = pyqtSignal(int, int, int)   # col, row, mode (1=add, 0=erase)

    PANEL_NAMES = {0: "MRI (input)", 1: "nnU-Net", 2: "Refined", 3: "Interactive"}
    PANEL_COLORS= {0: "#888888", 1: "#2196F3", 2: "#FF9800", 3: "#4CAF50"}

    def __init__(self, panel_idx: int, parent=None):
        super().__init__(parent)
        self.panel_idx   = panel_idx
        self.is_editable = (panel_idx == 3)   # only Interactive panel is paintable
        self._brush_size = 5
        self._paint_mode = 1                  # 1=add, 0=erase
        self._painting   = False
        self._pixmap_src : QPixmap | None = None
        self._zoom_factor : float = 1.0
        self._zoom_center : tuple = (0.5, 0.5)  # normalized center (0-1)
        self._max_zoom    : float = 8.0
        self._min_zoom    : float = 1.0


        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #1a1a2e; border: 2px solid " +
                           self.PANEL_COLORS[panel_idx] + ";")

        # Title label on top
        name  = self.PANEL_NAMES[panel_idx]
        color = self.PANEL_COLORS[panel_idx]
        self.title_label = QLabel(name, self)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet(
            f"color: {color}; font-weight: bold; font-size: 11px; background: transparent;")
        self.title_label.move(4, 4)
        self.title_label.resize(240, 18)

        if self.is_editable:
            self.setCursor(Qt.CrossCursor)

        self._placeholder()

    # ------------------------------------------------------------------
    def _placeholder(self):
        pix = QPixmap(240, 240)
        pix.fill(QColor("#1a1a2e"))
        painter = QPainter(pix)
        painter.setPen(QColor(self.PANEL_COLORS[self.panel_idx]))
        painter.setFont(QFont("Arial", 12))
        painter.drawText(pix.rect(), Qt.AlignCenter, self.PANEL_NAMES[self.panel_idx])
        painter.end()
        self.setPixmap(pix)

    # ------------------------------------------------------------------
    def set_image(self, qimg: QImage):
        pix = QPixmap.fromImage(qimg)
        self._pixmap_src = pix
        self._render_zoomed()

    def _render_zoomed(self):
        if self._pixmap_src is None:
            return
        pix = self._pixmap_src
        W, H = pix.width(), pix.height()
        lw, lh = self.width(), self.height()

        if self._zoom_factor <= 1.0:
            # No zoom — normal scaled display
            scaled = pix.scaled(self.size(),
                                Qt.KeepAspectRatio,
                                Qt.SmoothTransformation)
            self.setPixmap(scaled)
            return

        # ---- Zoomed display --------------------------------
        # Calculate crop region in source image coordinates
        crop_w = int(W / self._zoom_factor)
        crop_h = int(H / self._zoom_factor)

        # Center of zoom in source coordinates
        cx = int(self._zoom_center[0] * W)
        cy = int(self._zoom_center[1] * H)

        # Crop box
        x1 = max(0, cx - crop_w // 2)
        y1 = max(0, cy - crop_h // 2)
        x2 = min(W, x1 + crop_w)
        y2 = min(H, y1 + crop_h)

        # Adjust if hitting borders
        if x2 - x1 < crop_w:
            x1 = max(0, x2 - crop_w)
        if y2 - y1 < crop_h:
            y1 = max(0, y2 - crop_h)

        # Crop and scale to fill label
        cropped = pix.copy(x1, y1, x2-x1, y2-y1)
        scaled  = cropped.scaled(self.size(),
                                  Qt.KeepAspectRatio,
                                  Qt.SmoothTransformation)
        self.setPixmap(scaled)

    def _render_scaled(self, pix: QPixmap):
        self._render_zoomed()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.title_label.resize(self.width(), 18)
        if self._pixmap_src:
            self._render_zoomed()


    # ------------------------------------------------------------------
    # Brush size / mode  (called from MainWindow)
    def set_brush_size(self, size: int):
        self._brush_size = max(1, size)

    def set_paint_mode(self, mode: int):
        self._paint_mode = mode   # 1=add, 0=erase

    # ------------------------------------------------------------------
    # Mouse events — only active on the Interactive panel
    def _voxel_coords(self, pos: QPoint):
        pix = self.pixmap()
        if pix is None or self._pixmap_src is None:
            return None, None
        pw, ph = pix.width(),  pix.height()
        lw, lh = self.width(), self.height()
        ox = (lw - pw) // 2
        oy = (lh - ph) // 2
        px = pos.x() - ox
        py = pos.y() - oy
        if px < 0 or py < 0 or px >= pw or py >= ph:
            return None, None
        sw, sh = self._pixmap_src.width(), self._pixmap_src.height()
        if self._zoom_factor <= 1.0:
            col = int(px * sw / pw)
            row = int(py * sh / ph)
        else:
            crop_w = int(sw / self._zoom_factor)
            crop_h = int(sh / self._zoom_factor)
            cx = int(self._zoom_center[0] * sw)
            cy = int(self._zoom_center[1] * sh)
            x1 = max(0, min(sw - crop_w, cx - crop_w // 2))
            y1 = max(0, min(sh - crop_h, cy - crop_h // 2))
            col = int(x1 + px * crop_w / pw)
            row = int(y1 + py * crop_h / ph)
        col = max(0, min(sw - 1, col))
        row = max(0, min(sh - 1, row))
        return col, row

    def mousePressEvent(self, event):
        if not self.is_editable:
            return
        if event.button() in (Qt.LeftButton, Qt.RightButton):
            mode = 1 if event.button() == Qt.LeftButton else 0
            self._paint_mode = mode
            self._painting   = True
            col, row = self._voxel_coords(event.pos())
            if col is not None:
                self.paintOccurred.emit(col, row, mode)

    def mouseMoveEvent(self, event):
        if not self.is_editable or not self._painting:
            return
        col, row = self._voxel_coords(event.pos())
        if col is not None:
            self.paintOccurred.emit(col, row, self._paint_mode)

    def mouseReleaseEvent(self, event):
        if not self.is_editable:
            return
        self._painting = False

    def wheelEvent(self, event):
        if self._pixmap_src is None:
            event.ignore()
            return
        if event.modifiers() & Qt.ShiftModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self._zoom_factor = min(
                    self._zoom_factor * 1.15, self._max_zoom)
            else:
                self._zoom_factor = max(
                    self._zoom_factor / 1.15, self._min_zoom)
            pix = self.pixmap()
            if pix:
                pw = max(pix.width(), 1)
                ph = max(pix.height(), 1)
                lw, lh = self.width(), self.height()
                ox = (lw - pw) // 2
                oy = (lh - ph) // 2
                mx = (event.pos().x() - ox) / pw
                my = (event.pos().y() - oy) / ph
                if self._zoom_factor > 1.0:
                    self._zoom_center = (
                        max(0.0, min(1.0, mx)),
                        max(0.0, min(1.0, my)))
                else:
                    self._zoom_center = (0.5, 0.5)
            self._render_zoomed()
            event.accept()
        else:
            event.ignore()


# ---------------------------------------------------------------------------
# 6.  REFINEMENT THREAD  — runs inference off the main thread
# ---------------------------------------------------------------------------

class RefineThread(QThread):
    finished = pyqtSignal(np.ndarray)   # emits refined volume (H, W, D) binary
    error    = pyqtSignal(str)

    def __init__(self, model, image_vol, nnunet_vol, device, parent=None):
        super().__init__(parent)
        self.model      = model
        self.image_vol  = image_vol       # (H, W, D) float32 [0,1]
        self.nnunet_vol = nnunet_vol      # (H, W, D) float32 binary
        self.device     = device

    def run(self):
        try:
            H, W, D = self.image_vol.shape
            refined  = np.zeros((H, W, D), dtype=np.float32)
            self.model.eval()
            with torch.no_grad():
                for s in range(D):
                    mri_s  = self.image_vol[:, :, s]
                    pred_s = self.nnunet_vol[:, :, s]
                    inp    = np.stack([mri_s, pred_s], axis=0)[None]  # (1,2,H,W)
                    t      = torch.from_numpy(inp).float().to(self.device)
                    out    = self.model(t)                             # (1,1,H,W)
                    prob   = torch.sigmoid(out).squeeze().cpu().numpy()
                    refined[:, :, s] = prob
            binary = (refined > 0.5).astype(np.uint8)
            self.finished.emit(binary)
        except Exception as e:
            self.error.emit(traceback.format_exc())


# ---------------------------------------------------------------------------
# 7.  MAIN WINDOW
# ---------------------------------------------------------------------------

class InteractiveSegTool(QMainWindow):

    # -----------------------------------------------------------------------
    def __init__(self, args=None):
        super().__init__()
        self.setWindowTitle("Interactive Kidney Segmentation — Master Thesis Tool")
        self.resize(1400, 820)
        self.setStyleSheet(DARK_STYLE)

        # ---- state --------------------------------------------------------
        self.image_vol   : np.ndarray | None = None   # (H,W,D) float32 norm
        self.label_vol   : np.ndarray | None = None   # (H,W,D) binary
        self.nnunet_vol  : np.ndarray | None = None   # (H,W,D) binary
        self.refined_vol : np.ndarray | None = None   # (H,W,D) binary
        self.interac_vol : np.ndarray | None = None   # (H,W,D) binary (live edit)

        self.nib_ref     = None       # nibabel image for affine/header
        self.current_slice = 0
        self.n_slices      = 1
        self.brush_size    = 5
        self.paint_mode    = 1        # 1=add, 0=erase

        self._undo_stack : list[np.ndarray] = []
        self._redo_stack : list[np.ndarray] = []
        self._max_undo   = 30

        self.model  = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- build UI -----------------------------------------------------
        self._build_ui()
        self._build_menu()
        self._connect_signals()

        # ---- auto-load if CLI args given ----------------------------------
        if args:
            self._auto_load(args)
        else:
            self._try_auto_load_first_case()

        # ---- try loading model --------------------------------------------
        self._try_load_model()
        self.statusBar().showMessage("Ready.  Load a case to begin.")

    # =======================================================================
    # UI CONSTRUCTION
    # =======================================================================

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # ---------- LEFT: 4-panel canvas grid -------------------------------
        canvas_widget = QWidget()
        canvas_grid   = QGridLayout(canvas_widget)
        canvas_grid.setSpacing(4)
        canvas_grid.setContentsMargins(0, 0, 0, 0)

        self.canvases = [MRICanvas(i) for i in range(4)]
        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for (r, c), canvas in zip(positions, self.canvases):
            canvas_grid.addWidget(canvas, r, c)
        canvas_grid.setRowStretch(0, 1)
        canvas_grid.setRowStretch(1, 1)
        canvas_grid.setColumnStretch(0, 1)
        canvas_grid.setColumnStretch(1, 1)

        main_layout.addWidget(canvas_widget, stretch=5)

        # ---------- RIGHT: control panel ------------------------------------
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFixedWidth(280)
        ctrl_scroll.setStyleSheet("border: none;")

        ctrl_inner = QWidget()
        self.ctrl_layout = QVBoxLayout(ctrl_inner)
        self.ctrl_layout.setSpacing(8)
        self.ctrl_layout.setContentsMargins(4, 4, 4, 4)
        ctrl_scroll.setWidget(ctrl_inner)
        main_layout.addWidget(ctrl_scroll, stretch=0)

        # ---- Case selector ------------------------------------------------
        grp_case = QGroupBox("📂 Case")
        v = QVBoxLayout(grp_case)

        self.case_combo = QComboBox()
        self._populate_cases()
        v.addWidget(self.case_combo)

        btn_row = QHBoxLayout()
        self.btn_load_case  = QPushButton("Load Selected")
        self.btn_load_files = QPushButton("Browse…")
        btn_row.addWidget(self.btn_load_case)
        btn_row.addWidget(self.btn_load_files)
        v.addLayout(btn_row)
        self.ctrl_layout.addWidget(grp_case)

        # ---- Slice navigation ---------------------------------------------
        grp_slice = QGroupBox("🔢 Slice Navigation")
        v = QVBoxLayout(grp_slice)

        self.slice_label = QLabel("Slice: 0 / 0")
        self.slice_label.setAlignment(Qt.AlignCenter)
        v.addWidget(self.slice_label)

        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setMinimum(0)
        self.slice_slider.setMaximum(0)
        self.slice_slider.setValue(0)
        v.addWidget(self.slice_slider)

        row = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Prev")
        self.btn_next = QPushButton("Next ▶")
        row.addWidget(self.btn_prev)
        row.addWidget(self.btn_next)
        v.addLayout(row)
        self.ctrl_layout.addWidget(grp_slice)

        # ---- Brush --------------------------------------------------------
        grp_brush = QGroupBox("🖌️ Brush")
        v = QVBoxLayout(grp_brush)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Size:"))
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(1, 40)
        self.brush_spin.setValue(5)
        row1.addWidget(self.brush_spin)
        v.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_add   = QPushButton("➕ Add (L-click)")
        self.btn_erase = QPushButton("➖ Erase (R-click)")
        self.btn_add.setCheckable(True)
        self.btn_add.setChecked(True)
        self.btn_erase.setCheckable(True)
        row2.addWidget(self.btn_add)
        row2.addWidget(self.btn_erase)
        v.addLayout(row2)

        self.overlay_alpha_spin = QDoubleSpinBox()
        self.overlay_alpha_spin.setRange(0.1, 0.9)
        self.overlay_alpha_spin.setSingleStep(0.05)
        self.overlay_alpha_spin.setValue(0.40)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Overlay α:"))
        row3.addWidget(self.overlay_alpha_spin)
        v.addLayout(row3)

        self.chk_show_gt = QCheckBox("Show GT contour (yellow)")
        self.chk_show_gt.setChecked(True)
        v.addWidget(self.chk_show_gt)
        btn_reset_zoom = QPushButton("🔍 Reset Zoom (Shift+Scroll)")
        btn_reset_zoom.clicked.connect(self._reset_zoom)
        v.addWidget(btn_reset_zoom)
        self.ctrl_layout.addWidget(grp_brush)

        # ---- ML Refinement ------------------------------------------------
        grp_ml = QGroupBox("🤖 ML Refinement")
        v = QVBoxLayout(grp_ml)

        self.model_path_label = QLabel("Model: (not loaded)")
        self.model_path_label.setWordWrap(True)
        self.model_path_label.setStyleSheet("font-size: 9px; color: #aaa;")
        v.addWidget(self.model_path_label)

        self.btn_load_model = QPushButton("Load Model…")
        v.addWidget(self.btn_load_model)

        self.btn_run_refine = QPushButton("▶ Run ML Refinement")
        self.btn_run_refine.setEnabled(False)
        self.btn_run_refine.setStyleSheet("background: #FF9800; color: black; font-weight: bold;")
        v.addWidget(self.btn_run_refine)

        self.btn_copy_refined = QPushButton("Copy Refined → Interactive")
        self.btn_copy_refined.setEnabled(False)
        v.addWidget(self.btn_copy_refined)

        self.btn_copy_nnunet = QPushButton("Copy nnU-Net → Interactive")
        v.addWidget(self.btn_copy_nnunet)

        self.ctrl_layout.addWidget(grp_ml)

        # ---- Metrics -------------------------------------------------------
        grp_metrics = QGroupBox("📊 Dice Scores (vs GT)")
        v = QVBoxLayout(grp_metrics)

        for name, attr in [("nnU-Net",     "lbl_dice_nnunet"),
                            ("Refined",    "lbl_dice_refined"),
                            ("Interactive","lbl_dice_interac")]:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{name}:"))
            lbl = QLabel("—")
            lbl.setAlignment(Qt.AlignRight)
            lbl.setStyleSheet("font-weight: bold; color: #4CAF50;")
            setattr(self, attr, lbl)
            row.addWidget(lbl)
            v.addLayout(row)

        self.ctrl_layout.addWidget(grp_metrics)

        # ---- Undo/Redo -----------------------------------------------------
        grp_edit = QGroupBox("↩️ Edit History")
        v = QHBoxLayout(grp_edit)
        self.btn_undo = QPushButton("⟲ Undo")
        self.btn_redo = QPushButton("⟳ Redo")
        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)
        v.addWidget(self.btn_undo)
        v.addWidget(self.btn_redo)
        self.ctrl_layout.addWidget(grp_edit)

        # ---- Clear / Reset ------------------------------------------------
        grp_clear = QGroupBox("🗑️ Reset Interactive")
        v = QHBoxLayout(grp_clear)
        self.btn_clear_all = QPushButton("Clear All")
        self.btn_reset_nn  = QPushButton("Reset to nnU-Net")
        v.addWidget(self.btn_clear_all)
        v.addWidget(self.btn_reset_nn)
        self.ctrl_layout.addWidget(grp_clear)

        # ---- Save ----------------------------------------------------------
        grp_save = QGroupBox("💾 Save")
        v = QVBoxLayout(grp_save)
        self.btn_save_interactive = QPushButton("💾 Save Interactive Mask")
        self.btn_save_interactive.setStyleSheet(
            "background: #4CAF50; color: white; font-weight: bold; padding: 6px;")
        self.btn_save_screenshot  = QPushButton("📷 Save Screenshot")
        v.addWidget(self.btn_save_interactive)
        v.addWidget(self.btn_save_screenshot)
        self.ctrl_layout.addWidget(grp_save)

        # ---- Spacer -------------------------------------------------------
        self.ctrl_layout.addStretch()

        # ---- Status bar ---------------------------------------------------
        self.setStatusBar(QStatusBar())

    # -----------------------------------------------------------------------
    def _build_menu(self):
        mb = self.menuBar()
        file_menu = mb.addMenu("File")

        act_open_image = file_menu.addAction("Open Image…")
        act_open_image.triggered.connect(self._browse_image)
        act_open_pred  = file_menu.addAction("Open nnU-Net Prediction…")
        act_open_pred.triggered.connect(self._browse_pred)
        act_open_label = file_menu.addAction("Open Ground-Truth Label…")
        act_open_label.triggered.connect(self._browse_label)
        file_menu.addSeparator()
        act_save = file_menu.addAction("Save Interactive Mask")
        act_save.triggered.connect(self._save_interactive)
        file_menu.addSeparator()
        act_quit = file_menu.addAction("Quit")
        act_quit.triggered.connect(self.close)

        help_menu = mb.addMenu("Help")
        act_about = help_menu.addAction("About")
        act_about.triggered.connect(self._show_about)

    # -----------------------------------------------------------------------
    def _connect_signals(self):
        # Case loading
        self.btn_load_case.clicked.connect(self._load_selected_case)
        self.btn_load_files.clicked.connect(self._browse_image)

        # Slice navigation
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        self.btn_prev.clicked.connect(lambda: self._step_slice(-1))
        self.btn_next.clicked.connect(lambda: self._step_slice(+1))

        # Brush
        self.brush_spin.valueChanged.connect(self._on_brush_size_changed)
        self.btn_add.clicked.connect(lambda: self._set_paint_mode(1))
        self.btn_erase.clicked.connect(lambda: self._set_paint_mode(0))
        self.overlay_alpha_spin.valueChanged.connect(lambda _: self._refresh_all())
        self.chk_show_gt.stateChanged.connect(lambda _: self._refresh_all())

        # ML
        self.btn_load_model.clicked.connect(self._browse_model)
        self.btn_run_refine.clicked.connect(self._run_refinement)
        self.btn_copy_refined.clicked.connect(self._copy_refined_to_interactive)
        self.btn_copy_nnunet.clicked.connect(self._copy_nnunet_to_interactive)

        # Undo/Redo
        self.btn_undo.clicked.connect(self._undo)
        self.btn_redo.clicked.connect(self._redo)

        # Clear/Reset
        self.btn_clear_all.clicked.connect(self._clear_interactive)
        self.btn_reset_nn.clicked.connect(self._copy_nnunet_to_interactive)

        # Save
        self.btn_save_interactive.clicked.connect(self._save_interactive)
        self.btn_save_screenshot.clicked.connect(self._save_screenshot)

        # Canvas paint events
        self.canvases[3].paintOccurred.connect(self._on_paint)

    # =======================================================================
    # CASE POPULATION & LOADING
    # =======================================================================

    def _populate_cases(self):
        self.case_combo.clear()
        self.case_combo.addItem("(select a case)")
        # Auto-detect ALL cases from images folder
        import glob
        all_images = sorted(glob.glob(
            os.path.join(IMAGE_DIR, "case_*.nii.gz")))
        for img_path in all_images:
            name = os.path.basename(img_path).replace(".nii.gz", "")
            pred_path = os.path.join(PRED_DIR, f"{name}.nii.gz")
            if os.path.isfile(pred_path):
                self.case_combo.addItem(name)

    def _load_selected_case(self):
        name = self.case_combo.currentText()
        if name.startswith("("):
            return
        img_p   = os.path.join(IMAGE_DIR,  f"{name}.nii.gz")
        pred_p  = os.path.join(PRED_DIR,   f"{name}.nii.gz")
        label_p = os.path.join(LABEL_DIR,  f"{name}.nii.gz")

        if not os.path.isfile(img_p):
            QMessageBox.warning(self, "Not Found", f"Image not found:\n{img_p}")
            return

        pred_p  = pred_p  if os.path.isfile(pred_p)  else None
        label_p = label_p if os.path.isfile(label_p) else None
        self._load_case_files(img_p, pred_p, label_p)

    def _load_case_files(self, img_path, pred_path=None, label_path=None):
        try:
            vol, nib_img    = load_nifti(img_path)
            self.image_vol  = normalize_mri(vol)
            self.nib_ref    = nib_img
            H, W, D         = self.image_vol.shape
            self.n_slices   = D

            if pred_path:
                pv, _ = load_nifti(pred_path)
                self.nnunet_vol = (pv > 0.5).astype(np.uint8)
            else:
                self.nnunet_vol = np.zeros((H, W, D), dtype=np.uint8)
                self.statusBar().showMessage("[WARN] No nnU-Net prediction found — using empty mask.")

            if label_path:
                lv, _ = load_nifti(label_path)
                self.label_vol = (lv > 0.5).astype(np.uint8)
            else:
                self.label_vol = None

            self.refined_vol = None
            self.interac_vol = self.nnunet_vol.copy()
            self._undo_stack.clear()
            self._redo_stack.clear()

            self.current_slice = D // 2
            self.slice_slider.blockSignals(True)
            self.slice_slider.setMaximum(D - 1)
            self.slice_slider.setValue(self.current_slice)
            self.slice_slider.blockSignals(False)

            self._update_ml_buttons()
            self._refresh_all()
            self._update_dice_display()
            self.statusBar().showMessage(
                f"Loaded: {os.path.basename(img_path)}  |  shape: {self.image_vol.shape}"
            )
        except Exception:
            QMessageBox.critical(self, "Load Error", traceback.format_exc())

    def _auto_load(self, args):
        img_p   = getattr(args, "image", None)
        pred_p  = getattr(args, "pred",  None)
        label_p = getattr(args, "label", None)
        if img_p and os.path.isfile(img_p):
            self._load_case_files(img_p, pred_p, label_p)

    def _try_auto_load_first_case(self):
        # silently load case_0025 (best showcase) if available
        for name in ["case_0025", "case_0001"]:
            img_p = os.path.join(IMAGE_DIR, f"{name}.nii.gz")
            if os.path.isfile(img_p):
                idx = self.case_combo.findText(name)
                if idx >= 0:
                    self.case_combo.setCurrentIndex(idx)
                self._load_selected_case()
                return

    # =======================================================================
    # FILE BROWSE HELPERS
    # =======================================================================

    def _browse_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open MRI Image", IMAGE_DIR,
                                           "NIfTI (*.nii *.nii.gz)")
        if p:
            pred_p  = os.path.join(PRED_DIR,  os.path.basename(p))
            label_p = os.path.join(LABEL_DIR, os.path.basename(p))
            pred_p  = pred_p  if os.path.isfile(pred_p)  else None
            label_p = label_p if os.path.isfile(label_p) else None
            self._load_case_files(p, pred_p, label_p)

    def _browse_pred(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open nnU-Net Prediction", PRED_DIR,
                                           "NIfTI (*.nii *.nii.gz)")
        if p and self.nnunet_vol is not None:
            pv, _ = load_nifti(p)
            self.nnunet_vol = (pv > 0.5).astype(np.uint8)
            self._refresh_all()
            self._update_dice_display()

    def _browse_label(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open Ground-Truth Label", LABEL_DIR,
                                           "NIfTI (*.nii *.nii.gz)")
        if p:
            lv, _ = load_nifti(p)
            self.label_vol = (lv > 0.5).astype(np.uint8)
            self._refresh_all()
            self._update_dice_display()

    # =======================================================================
    # MODEL LOADING & REFINEMENT
    # =======================================================================

    def _try_load_model(self):
        if not MODEL_AVAILABLE:
            return
        pth = find_best_model()
        if pth:
            self._load_model_from_path(pth)

    def _browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load Model Weights", RUNS_DIR,
                                           "PyTorch (*.pth *.pt)")
        if p:
            self._load_model_from_path(p)

    def _load_model_from_path(self, pth: str):
        if not MODEL_AVAILABLE:
            self.statusBar().showMessage("[WARN] AttentionUNet not importable.")
            return
        try:
            self.model = AttentionUNet(in_channels=2, base_features=32)
            state = torch.load(pth, map_location=self.device)
            # handle wrapped state dicts
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            elif isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.model.load_state_dict(state, strict=False)
            self.model.to(self.device)
            self.model.eval()
            short = os.path.relpath(pth, RUNS_DIR) if RUNS_DIR in pth else os.path.basename(pth)
            self.model_path_label.setText(f"Model: {short}")
            self.btn_run_refine.setEnabled(self.image_vol is not None)
            self.statusBar().showMessage(f"Model loaded: {os.path.basename(pth)}")
        except Exception:
            QMessageBox.critical(self, "Model Load Error", traceback.format_exc())

    def _update_ml_buttons(self):
        loaded = self.image_vol is not None
        self.btn_run_refine.setEnabled(loaded and self.model is not None)
        self.btn_copy_refined.setEnabled(loaded and self.refined_vol is not None)
        self.btn_copy_nnunet.setEnabled(loaded)

    def _run_refinement(self):
        if self.image_vol is None or self.model is None:
            return
        self.btn_run_refine.setEnabled(False)
        self.statusBar().showMessage("Running ML refinement… please wait.")
        self._refine_thread = RefineThread(
            self.model, self.image_vol, self.nnunet_vol.astype(np.float32),
            self.device, parent=self
        )
        self._refine_thread.finished.connect(self._on_refinement_done)
        self._refine_thread.error.connect(self._on_refinement_error)
        self._refine_thread.start()

    @pyqtSlot(np.ndarray)
    def _on_refinement_done(self, binary: np.ndarray):
        self.refined_vol = binary
        self.btn_run_refine.setEnabled(True)
        self.btn_copy_refined.setEnabled(True)
        self._refresh_all()
        self._update_dice_display()
        self.statusBar().showMessage("ML refinement complete!")

    @pyqtSlot(str)
    def _on_refinement_error(self, msg: str):
        self.btn_run_refine.setEnabled(True)
        QMessageBox.critical(self, "Refinement Error", msg)

    def _copy_refined_to_interactive(self):
        if self.refined_vol is not None:
            self._push_undo()
            self.interac_vol = self.refined_vol.copy()
            self._refresh_panel(3)
            self._update_dice_display()

    def _copy_nnunet_to_interactive(self):
        if self.nnunet_vol is not None:
            self._push_undo()
            self.interac_vol = self.nnunet_vol.copy()
            self._refresh_panel(3)
            self._update_dice_display()

    # =======================================================================
    # SLICE NAVIGATION
    # =======================================================================

    def _on_slice_changed(self, value: int):
        self.current_slice = value
        self.slice_label.setText(f"Slice: {value} / {max(0, self.n_slices - 1)}")
        self._refresh_all()

    def _step_slice(self, delta: int):
        new_val = np.clip(self.current_slice + delta, 0, self.n_slices - 1)
        self.slice_slider.setValue(int(new_val))

    def wheelEvent(self, event):
        if event.modifiers() & Qt.ShiftModifier:
            event.ignore()
            return
        delta = -1 if event.angleDelta().y() > 0 else 1
        self._step_slice(delta)

    # =======================================================================
    # PAINTING
    # =======================================================================

    def _on_brush_size_changed(self, val: int):
        self.brush_size = val
        for c in self.canvases:
            c.set_brush_size(val)

    def _set_paint_mode(self, mode: int):
        self.paint_mode = mode
        self.btn_add.setChecked(mode == 1)
        self.btn_erase.setChecked(mode == 0)
        for c in self.canvases:
            c.set_paint_mode(mode)

    @pyqtSlot(int, int, int)
    def _on_paint(self, col: int, row: int, mode: int):
        if self.interac_vol is None:
            return

        # Convert rotated display coordinates back to volume coordinates
        H, W, D = self.interac_vol.shape

        orig_row = col
        orig_col = W - 1 - row

        orig_row = int(np.clip(orig_row, 0, H - 1))
        orig_col = int(np.clip(orig_col, 0, W - 1))

        if (not self._undo_stack or
                not np.array_equal(
                    self._undo_stack[-1][:, :, self.current_slice],
                    self.interac_vol[:, :, self.current_slice])):
            self._push_undo()

        s      = self.current_slice
        radius = self.brush_size

        rr_min = max(0,     orig_row - radius)
        rr_max = min(H - 1, orig_row + radius)
        cc_min = max(0,     orig_col - radius)
        cc_max = min(W - 1, orig_col + radius)

        for rr in range(rr_min, rr_max + 1):
            for cc in range(cc_min, cc_max + 1):
                if (rr-orig_row)**2 + (cc-orig_col)**2 <= radius**2:
                    self.interac_vol[rr, cc, s] = 1 if mode == 1 else 0

        self._refresh_panel(3)
        self._update_dice_display_slice_only()

    # =======================================================================
    # UNDO / REDO
    # =======================================================================

    def _push_undo(self):
        if self.interac_vol is None:
            return
        self._undo_stack.append(self.interac_vol.copy())
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self.btn_undo.setEnabled(True)
        self.btn_redo.setEnabled(False)

    def _undo(self):
        if not self._undo_stack:
            return
        self._redo_stack.append(self.interac_vol.copy())
        self.interac_vol = self._undo_stack.pop()
        self.btn_redo.setEnabled(True)
        self.btn_undo.setEnabled(bool(self._undo_stack))
        self._refresh_panel(3)
        self._update_dice_display()

    def _redo(self):
        if not self._redo_stack:
            return
        self._undo_stack.append(self.interac_vol.copy())
        self.interac_vol = self._redo_stack.pop()
        self.btn_undo.setEnabled(True)
        self.btn_redo.setEnabled(bool(self._redo_stack))
        self._refresh_panel(3)
        self._update_dice_display()
    def _reset_zoom(self):
        for canvas in self.canvases:
            canvas._zoom_factor = 1.0
            canvas._zoom_center = (0.5, 0.5)
            if canvas._pixmap_src:
                canvas._render_zoomed()
        self.statusBar().showMessage("Zoom reset")
    def _clear_interactive(self):
        if self.interac_vol is None:
            return
        self._push_undo()
        self.interac_vol = np.zeros_like(self.interac_vol)
        self._refresh_panel(3)
        self._update_dice_display()

    # =======================================================================
    # RENDERING
    # =======================================================================

    def _refresh_all(self):
        for i in range(4):
            self._refresh_panel(i)

    def _refresh_panel(self, idx: int):
        if self.image_vol is None:
            return
        s     = self.current_slice
        alpha = self.overlay_alpha_spin.value()
        show_gt = self.chk_show_gt.isChecked()

        mri_s  = self.image_vol[:, :, s]
        gt_s   = self.label_vol[:, :, s] if (show_gt and self.label_vol is not None) else None

        if idx == 0:
            qimg = slice_to_qimage(mri_s, None, gt_s, alpha)
        elif idx == 1:
            mask = self.nnunet_vol[:, :, s] if self.nnunet_vol is not None else None
            qimg = slice_to_qimage(mri_s, mask, gt_s, alpha)
        elif idx == 2:
            mask = self.refined_vol[:, :, s] if self.refined_vol is not None else None
            qimg = slice_to_qimage(mri_s, mask, gt_s, alpha)
        else:  # idx == 3
            mask = self.interac_vol[:, :, s] if self.interac_vol is not None else None
            qimg = slice_to_qimage(mri_s, mask, gt_s, alpha)

        self.canvases[idx].set_image(qimg)

    # =======================================================================
    # DICE DISPLAY
    # =======================================================================

    def _update_dice_display(self):
        if self.label_vol is None:
            for lbl in [self.lbl_dice_nnunet, self.lbl_dice_refined, self.lbl_dice_interac]:
                lbl.setText("No GT")
            return
        gt = self.label_vol

        def fmt(vol):
            if vol is None:
                return "—"
            d = compute_dice(vol, gt)
            color = "#4CAF50" if d >= 0.6 else ("#FF9800" if d >= 0.4 else "#f44336")
            return f'<span style="color:{color}; font-weight:bold;">{d:.4f}</span>'

        self.lbl_dice_nnunet.setText(fmt(self.nnunet_vol))
        self.lbl_dice_refined.setText(fmt(self.refined_vol))
        self.lbl_dice_interac.setText(fmt(self.interac_vol))

        for lbl in [self.lbl_dice_nnunet, self.lbl_dice_refined, self.lbl_dice_interac]:
            lbl.setTextFormat(Qt.RichText)

    def _update_dice_display_slice_only(self):
        """Faster update: only recompute on current slice."""
        if self.label_vol is None:
            return
        s  = self.current_slice
        gt = self.label_vol[:, :, s]

        def fmt_slice(vol):
            if vol is None:
                return "—"
            d = compute_dice(vol[:, :, s], gt)
            color = "#4CAF50" if d >= 0.6 else ("#FF9800" if d >= 0.4 else "#f44336")
            return f'<span style="color:{color}; font-weight:bold;">s{s}: {d:.3f}</span>'

        self.lbl_dice_interac.setText(fmt_slice(self.interac_vol))
        self.lbl_dice_interac.setTextFormat(Qt.RichText)

    # =======================================================================
    # SAVE / SCREENSHOT
    # =======================================================================

    def _save_interactive(self):
        if self.interac_vol is None or self.nib_ref is None:
            QMessageBox.warning(self, "Nothing to Save", "Load a case first.")
            return
        default_name = "interactive_result.nii.gz"
        if self.case_combo.currentText() and not self.case_combo.currentText().startswith("("):
            default_name = f"{self.case_combo.currentText()}_interactive.nii.gz"
        out_p, _ = QFileDialog.getSaveFileName(
            self, "Save Interactive Mask", os.path.join(OUTPUT_DIR, default_name),
            "NIfTI (*.nii.gz)"
        )
        if out_p:
            save_nifti(self.interac_vol, self.nib_ref, out_p)
            QMessageBox.information(self, "Saved", f"Saved to:\n{out_p}")
            self.statusBar().showMessage(f"Saved: {out_p}")

    def _save_screenshot(self):
        default_name = "screenshot.png"
        if self.case_combo.currentText() and not self.case_combo.currentText().startswith("("):
            default_name = f"{self.case_combo.currentText()}_s{self.current_slice}.png"
        out_p, _ = QFileDialog.getSaveFileName(
            self, "Save Screenshot", os.path.join(OUTPUT_DIR, default_name),
            "PNG (*.png)"
        )
        if out_p:
            pix = self.centralWidget().grab()
            pix.save(out_p)
            self.statusBar().showMessage(f"Screenshot saved: {out_p}")

    # =======================================================================
    # ABOUT
    # =======================================================================

    def _show_about(self):
        QMessageBox.about(self, "About",
            "<b>Interactive Kidney Segmentation Tool</b><br>"
            "Master Thesis — Medical Image Analysis<br><br>"
            "Pipeline:<br>"
            "Stage 1: nnU-Net automatic segmentation<br>"
            "Stage 2: AttentionUNet ML refinement<br>"
            "Stage 3: User interactive correction<br><br>"
            "Results (5-fold CV, n=100):<br>"
            "&nbsp;&nbsp;nnU-Net Dice: 0.4256 ± 0.124<br>"
            "&nbsp;&nbsp;Refined Dice: 0.4541 ± 0.139 (p=0.0302)<br>"
            "&nbsp;&nbsp;HD95: 25.81 → 13.47 voxels (−47.8%, p&lt;0.001)"
        )


# ---------------------------------------------------------------------------
# 8.  DARK STYLESHEET
# ---------------------------------------------------------------------------

DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #12121f;
    color: #e0e0e0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 11px;
}
QGroupBox {
    border: 1px solid #333355;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 6px;
    font-weight: bold;
    color: #9090cc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
QPushButton {
    background-color: #1e1e3a;
    border: 1px solid #444466;
    border-radius: 4px;
    padding: 5px 8px;
    color: #ccccee;
}
QPushButton:hover  { background-color: #2a2a55; }
QPushButton:pressed{ background-color: #111133; }
QPushButton:checked{ background-color: #3a3a7a; border: 1px solid #7777cc; }
QPushButton:disabled{ color: #555566; }
QSlider::groove:horizontal {
    height: 6px; background: #222244; border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #6666aa; width: 14px; height: 14px;
    margin: -4px 0; border-radius: 7px;
}
QSlider::sub-page:horizontal { background: #4444aa; border-radius: 3px; }
QComboBox {
    background-color: #1e1e3a; border: 1px solid #444466;
    border-radius: 4px; padding: 3px 6px; color: #ccccee;
}
QComboBox QAbstractItemView { background-color: #1a1a30; color: #ccccee; }
QSpinBox, QDoubleSpinBox {
    background-color: #1e1e3a; border: 1px solid #444466;
    border-radius: 4px; padding: 2px 4px; color: #ccccee;
}
QScrollBar:vertical {
    background: #12121f; width: 10px; border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #333355; border-radius: 5px; min-height: 20px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QStatusBar { background: #0d0d1a; color: #8888aa; font-size: 10px; }
QMenuBar { background: #0d0d1a; color: #ccccee; }
QMenuBar::item:selected { background: #1e1e3a; }
QMenu { background: #1a1a30; color: #ccccee; border: 1px solid #333355; }
QMenu::item:selected { background: #2a2a55; }
QCheckBox { color: #ccccee; spacing: 6px; }
QCheckBox::indicator {
    width: 14px; height: 14px; border: 1px solid #555577;
    border-radius: 3px; background: #1e1e3a;
}
QCheckBox::indicator:checked { background: #4444aa; }
QLabel { color: #ccccee; }
QScrollArea { border: none; background: transparent; }
"""

# ---------------------------------------------------------------------------
# 9.  ENTRY POINT
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Interactive Kidney Segmentation Tool")
    parser.add_argument("--image", type=str, default=None, help="Path to MRI .nii.gz")
    parser.add_argument("--pred",  type=str, default=None, help="Path to nnU-Net prediction .nii.gz")
    parser.add_argument("--label", type=str, default=None, help="Path to ground-truth .nii.gz")
    parser.add_argument("--model", type=str, default=None, help="Path to best_model.pth")
    return parser.parse_args()


def main():
    args = parse_args()
    app  = QApplication(sys.argv)
    app.setApplicationName("Interactive Kidney Segmentation")
    app.setStyle("Fusion")

    window = InteractiveSegTool(args=args if args.image else None)

    # If model path given via CLI, load it
    if args.model and os.path.isfile(args.model):
        window._load_model_from_path(args.model)

    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()