"""
Trajectory Smoother (PyQt6, Dark Mode)
-------------------------------------
Open‑source PyQt6 widget to load a JSON file with an "actions" array of
{"at": <milliseconds>, "pos": <value>} and round sharp ramps (cliffs)
into smooth curves using a Hann (raised‑cosine) corner‑rounding filter
applied to the discrete velocity, then re‑integrated.

Features
- Load a source JSON file (schema: {"actions": [{"at": ms, "pos": val}, ...]} )
- Adjustable "Rounding (s)" knob controlling ease/rounding time
- Adjustable internal resample rate (Hz)
- Plot original vs smoothed trajectory (time in seconds)
- Export smoothed JSON back to the original action timestamps
- **Live refresh**: plot updates automatically when knobs change
- Optional **Refresh** button to reapply current settings
- **Remembers last directory** across sessions via a small config file
- Dark Fusion theme, clean shutdown (process exits on window close)

Dependencies: PyQt6, matplotlib, numpy
"""

import sys
import os
import json
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QStatusBar,
    QMessageBox, QDoubleSpinBox, QSpinBox, QFormLayout, QGroupBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPalette, QColor
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".trajectory_smoother_qt.json")

# ---------------------------- Smoothing core ---------------------------- #

def hann_corner_rounding(times_s, positions, rate_hz=100, ease_seconds=0.5):
    """Round cliffs by smoothing the discrete velocity with a Hann window.

    Steps:
      1) Resample positions onto a uniform time grid at `rate_hz`.
      2) Compute discrete velocity v[k] via first differences.
      3) Convolve v with a Hann window of length ~ ease_seconds * rate_hz.
      4) Integrate v back to position, anchoring at the initial value.

    Returns: (t_uniform, y_smooth)
    """
    times_s = np.asarray(times_s, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if times_s.size == 0:
        return np.array([]), np.array([])

    # Uniform grid
    dt = 1.0 / float(rate_hz)
    t_uniform = np.arange(times_s[0], times_s[-1] + 1e-12, dt)

    # Interpolate onto grid
    y = np.interp(t_uniform, times_s, positions)

    # Build Hann window length from knob
    win_len = int(max(0.0, ease_seconds) * float(rate_hz))
    if win_len < 3:
        # Too small to smooth; return original resampled
        return t_uniform, y

    # Ensure odd length (nicer centering) and at least 3
    if win_len % 2 == 0:
        win_len += 1

    window = np.hanning(win_len)
    window /= window.sum()

    # Discrete velocity on grid (units per second)
    v = np.diff(np.concatenate(([y[0]], y))) / dt

    # Smooth the velocity
    v_smooth = np.convolve(v, window, mode='same')

    # Integrate back to position, anchor at initial value
    y_smooth = np.cumsum(v_smooth) * dt + y[0]

    return t_uniform, y_smooth


def export_to_original_times(output_path, original_ms, smooth_t_s, smooth_y):
    """Export smoothed positions sampled back at the original action times.
    Writes a JSON with {"actions": [{"at": ms, "pos": int(value)}, ...]}.
    """
    original_s = np.asarray(original_ms, dtype=float) / 1000.0
    smooth_y_at_orig = np.interp(original_s, smooth_t_s, smooth_y)
    smooth_y_at_orig = np.clip(smooth_y_at_orig, 0.0, 100.0)
    actions = [{"at": int(ms), "pos": int(round(val))}
               for ms, val in zip(original_ms, smooth_y_at_orig)]
    data = {"actions": actions}
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def export_uniform_series(output_path, t_u, y_s, decimals=0):
    """
    Export the smoothed uniform-grid series (the orange curve) exactly as shown.
    - t_u: seconds (uniform grid)
    - y_s: smoothed positions
    - decimals=0 -> write integer 'pos'; >0 -> write rounded floats
    Always clamps to [0, 100].
    """
    t_u = np.asarray(t_u, dtype=float)
    y_s = np.asarray(y_s, dtype=float)
    y_s = np.clip(y_s, 0.0, 100.0)

    at_ms = (t_u * 1000.0).astype(int)
    if decimals <= 0:
        pos_vals = [int(round(v)) for v in y_s]
    else:
        pos_vals = [round(float(v), decimals) for v in y_s]

    actions = [{"at": int(ms), "pos": pv} for ms, pv in zip(at_ms, pos_vals)]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"actions": actions}, f, indent=2)

# ----------------------------- Qt UI Layer ------------------------------ #

class SmootherWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Trajectory Smoother - PyQt6")
        self.setMinimumSize(1100, 750)
        self.current_path = None
        self.actions = None  # list of dicts with 'at', 'pos'
        self.last_dir = self._load_last_dir()

        # Central widget + layouts
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout()
        central.setLayout(root)

        # Left pane: controls
        left_col = QVBoxLayout()
        root.addLayout(left_col, 1)

        # File buttons
        file_row = QHBoxLayout()
        self.load_btn = QPushButton("Load JSON…")
        self.refresh_btn = QPushButton("Refresh")
        self.export_btn = QPushButton("Export Smoothed…")
        self.export_btn.setEnabled(False)
        self.load_btn.clicked.connect(self.on_load_json)
        self.refresh_btn.clicked.connect(self.on_apply)
        self.export_btn.clicked.connect(self.on_export_json)
        file_row.addWidget(self.load_btn)
        file_row.addWidget(self.refresh_btn)
        file_row.addWidget(self.export_btn)
        left_col.addLayout(file_row)

        # Knobs group
        knobs_group = QGroupBox("Smoothing & Transform Controls")
        knobs_form = QFormLayout(knobs_group)
        # Rounding and resample
        self.knob_round_s = QDoubleSpinBox()
        self.knob_round_s.setRange(0.0, 3.0)
        self.knob_round_s.setSingleStep(0.05)
        self.knob_round_s.setValue(0.50)  # default 0.5 s
        self.knob_rate_hz = QSpinBox()
        self.knob_rate_hz.setRange(10, 2000)
        self.knob_rate_hz.setSingleStep(10)
        self.knob_rate_hz.setValue(100)
        # New: scale and offset
        self.knob_scale = QDoubleSpinBox()
        self.knob_scale.setRange(0.1, 10.0)
        self.knob_scale.setSingleStep(0.05)
        self.knob_scale.setValue(1.00)
        self.knob_offset = QDoubleSpinBox()
        self.knob_offset.setRange(-1000.0, 1000.0)
        self.knob_offset.setSingleStep(1.0)
        self.knob_offset.setValue(0.0)
        knobs_form.addRow("Rounding (s)", self.knob_round_s)
        knobs_form.addRow("Resample Rate (Hz)", self.knob_rate_hz)
        knobs_form.addRow("Position Scale (×)", self.knob_scale)
        knobs_form.addRow("Position Offset (Δ)", self.knob_offset)
        left_col.addWidget(knobs_group)

        # Live refresh on value changes
        self.knob_round_s.valueChanged.connect(self.on_knob_changed)
        self.knob_rate_hz.valueChanged.connect(self.on_knob_changed)
        self.knob_scale.valueChanged.connect(self.on_knob_changed)
        self.knob_offset.valueChanged.connect(self.on_knob_changed)

        # File label
        self.file_label = QLabel("No file loaded.")
        self.file_label.setWordWrap(True)
        left_col.addWidget(self.file_label)

        # Spacer
        left_col.addStretch(1)

        # Right pane: plot + stats
        right_col = QVBoxLayout()
        root.addLayout(right_col, 3)

        self.figure = Figure(figsize=(6, 5))
        self.canvas = FigureCanvas(self.figure)
        right_col.addWidget(self.canvas)

        # Stats area: table with key metrics
        from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView, QGroupBox as _QGB, QVBoxLayout as _QVL
        stats_group = _QGB("Stats")
        stats_layout = _QVL(stats_group)
        self.stats_table = QTableWidget(0, 2)
        self.stats_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.stats_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.stats_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.stats_table.setEditTriggers(self.stats_table.EditTrigger.NoEditTriggers)
        stats_layout.addWidget(self.stats_table)
        right_col.addWidget(stats_group)

        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)

    # ----------------------- Config persistence ----------------------- #
    def _load_last_dir(self):
        try:
            if os.path.exists(CONFIG_PATH):
                with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                    cfg = json.load(f)
                d = cfg.get('last_dir')
                if d and os.path.isdir(d):
                    return d
        except Exception:
            pass
        # Fallback: directory of this script/executable or cwd
        base = os.path.dirname(os.path.abspath(sys.argv[0])) or os.getcwd()
        return base

    def _save_last_dir(self):
        try:
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump({'last_dir': self.last_dir}, f, indent=2)
        except Exception:
            pass

    # ----------------------- UI Wiring ----------------------- #
    def on_load_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select JSON", self.last_dir, "JSON Files (*.json)")
        if not path:
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if 'actions' not in data or not isinstance(data['actions'], list):
                raise ValueError("JSON does not contain an 'actions' array.")
            self.actions = data['actions']
            self.current_path = path
            self.last_dir = os.path.dirname(path)
            self._save_last_dir()
            self.file_label.setText(f"Loaded: {os.path.basename(path)}")
            self.export_btn.setEnabled(True)
            self.on_apply()
            self.status.showMessage(f"Loaded {os.path.basename(path)} with {len(self.actions)} actions.")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load file:{e}")

    def on_knob_changed(self, *args):
        # Live refresh plot on parameter tweak
        if self.actions:
            self.plot_current()

    def on_apply(self):
        if not self.actions:
            return
        self.plot_current()  # recompute with current knob values

    def on_export_json(self):
        if not self.actions:
            return
        suggested_name = "smoothed_" + (os.path.basename(self.current_path) if self.current_path else "trajectory.json")
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Smoothed JSON",
            os.path.join(self.last_dir, suggested_name),
            "JSON Files (*.json)"
        )
        if not out_path:
            return
        try:
            # Original series
            times_ms = [int(a['at']) for a in self.actions]
            times_s = np.array(times_ms, dtype=float) / 1000.0
            positions = np.array([float(a['pos']) for a in self.actions], dtype=float)

            # Apply scale/offset BEFORE smoothing, clamp to [0,100]
            scale = float(self.knob_scale.value())
            offset = float(self.knob_offset.value())
            positions = np.clip(positions * scale + offset, 0.0, 100.0)

            # Smooth → orange line (uniform grid)
            rate = int(self.knob_rate_hz.value())
            ease = float(self.knob_round_s.value())
            t_u, y_s = hann_corner_rounding(times_s, positions, rate_hz=rate, ease_seconds=ease)
            y_s = np.clip(y_s, 0.0, 100.0)

            # Export EXACTLY the orange curve points (uniform grid)
            export_uniform_series(out_path, t_u, y_s, decimals=0)

            self.last_dir = os.path.dirname(out_path)
            self._save_last_dir()
            self.status.showMessage(f"Exported smoothed JSON to {out_path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export JSON:{e}")

    # ----------------------- Plotting ------------------------ #
    def _fill_stats_table(self, stats_dict):
        from PyQt6.QtWidgets import QTableWidgetItem
        self.stats_table.setRowCount(0)
        for key, val in stats_dict.items():
            r = self.stats_table.rowCount()
            self.stats_table.insertRow(r)
            self.stats_table.setItem(r, 0, QTableWidgetItem(str(key)))
            self.stats_table.setItem(r, 1, QTableWidgetItem(str(val)))

    def plot_current(self):
        times_ms = [int(a['at']) for a in self.actions]
        times_s = np.array(times_ms, dtype=float) / 1000.0
        positions = np.array([float(a['pos']) for a in self.actions], dtype=float)

        rate = int(self.knob_rate_hz.value())
        ease = float(self.knob_round_s.value())
        scale = float(self.knob_scale.value())
        offset = float(self.knob_offset.value())

        # Apply scale/offset to original before smoothing
        positions_adj = positions * scale + offset
        positions_adj = np.clip(positions_adj, 0.0, 100.0)

        # Compute smoothed
        t_u, y_s = hann_corner_rounding(times_s, positions_adj, rate_hz=rate, ease_seconds=ease)
        y_s = np.clip(y_s, 0.0, 100.0)

        # Stats (original -> after transform for meaningful range)
        duration = times_s[-1] - times_s[0] if len(times_s) > 1 else 0.0
        pos_min, pos_max = float(np.min(positions_adj)), float(np.max(positions_adj))

        # Slew/accel from smoothed uniform grid
        v = None
        if len(t_u) > 2:
            dt = np.mean(np.diff(t_u))
            v = np.diff(np.concatenate(([y_s[0]], y_s))) / dt           # units/s
            a = np.diff(np.concatenate(([v[0]], v))) / dt               # units/s^2
            max_slew_up = float(np.max(v))
            max_slew_down = float(np.min(v))
            max_accel_abs = float(np.max(np.abs(a)))
            p95_accel_abs = float(np.percentile(np.abs(a), 95))
            mean_accel_abs = float(np.mean(np.abs(a)))
        else:
            max_slew_up = max_slew_down = max_accel_abs = p95_accel_abs = mean_accel_abs = 0.0

        # Plot
        self.figure.clear()
        if self.chk_velocity.isChecked() and v is not None:
            ax1 = self.figure.add_subplot(211)
            ax2 = self.figure.add_subplot(212, sharex=ax1)
            ax1.step(times_s, positions_adj, where='post', label='Original (adj)', alpha=0.6)
            ax1.plot(t_u, y_s, label=f'Smoothed (ease={ease:.2f}s, {rate} Hz)')
            ax1.set_ylabel('Position')
            ax1.set_ylim(0.0, 100.0)
            #ax1.set_xlim(0, 1)
            ax1.grid(True, linestyle='--', alpha=0.6)
            ax1.legend(loc='best')

            t_v = t_u  # v derived on same grid
            ax2.plot(t_v, v, label='Velocity (smoothed)', alpha=0.9)
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Velocity [u/s]')
            #ax2.set_xlim(0, 1)
            ax2.grid(True, linestyle='--', alpha=0.6)
            ax2.legend(loc='best')
        else:
            ax = self.figure.add_subplot(111)
            ax.step(times_s, positions_adj, where='post', label='Original (adj)', alpha=0.6)
            ax.plot(t_u, y_s, label=f'Smoothed (ease={ease:.2f}s, {rate} Hz)')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Position')
            ax.set_title('Trajectory Smoothing')
            ax.set_ylim(0.0, 100.0)
            #ax.set_xlim(0, 1)
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend()
        self.canvas.draw()

        # Table
        stats = {
            'Samples (orig)': len(times_s),
            'Duration (s)': f"{duration:.3f}",
            'Position min (adj, clamped)': f"{pos_min:.2f}",
            'Position max (adj, clamped)': f"{pos_max:.2f}",
            'Max slew up (smoothed) [u/s]': f"{max_slew_up:.2f}",
            'Max slew down (smoothed) [u/s]': f"{max_slew_down:.2f}",
            'Max |accel| (smoothed) [u/s^2]': f"{max_accel_abs:.2f}",
            'P95 |accel| (smoothed) [u/s^2]': f"{p95_accel_abs:.2f}",
            'Mean |accel| (smoothed) [u/s^2]': f"{mean_accel_abs:.2f}",
            'Scale ×': f"{scale:.2f}",
            'Offset Δ': f"{offset:.2f}",
        }
        self._fill_stats_table(stats)

    # ------------------------- Clean Exit ------------------------- #
    def closeEvent(self, event):
        try:
            QApplication.instance().quit()
        finally:
            os._exit(0)  # ensure interpreter terminates even with background threads

# ------------------------- Dark Theme ------------------------- #

def apply_dark_palette(app):
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.WindowText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ToolTipBase, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.ToolTipText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Text, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.BrightText, Qt.GlobalColor.red)
    palette.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.HighlightedText, Qt.GlobalColor.black)
    app.setPalette(palette)

# ------------------------------------------------------------------------ #

if __name__ == '__main__':
    app = QApplication(sys.argv)
    apply_dark_palette(app)
    w = SmootherWindow()
    w.show()
    sys.exit(app.exec())
