# cuSTFold/gui/main_window.py
import sys
import os
import traceback
import builtins
import qdarkstyle # Import dark style library
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QScrollArea,
                             QGridLayout, QLabel, QLineEdit, QPushButton, QComboBox, QFrame,
                             QFileDialog, QCheckBox, QGroupBox, QSpinBox, QSizePolicy,
                             QDoubleSpinBox, QTextEdit, QProgressBar, QMessageBox, QDialog,
                             QSpacerItem, QStackedWidget)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QSize, QTimer
from PyQt6.QtGui import QIcon, QPixmap, QFont, QPalette, QColor, QPainter, QBrush, QLinearGradient

# Import models and utils using relative paths
from ..models import (create_model_instance, get_available_algorithms,
                      get_available_versions, find_and_register_implementations)
from ..utils.config_parser import get_algorithm_definition
from .. import config_global as cfg # Import global config

# --- Worker Thread (Complete Code - No changes needed) ---
class FusionThread(QThread):
    progress_signal = pyqtSignal(int, str) # Percentage (-1 for message only), message
    result_signal = pyqtSignal(object) # Result object or exception
    finished_signal = pyqtSignal()

    def __init__(self, model_instance, predict_args):
        super().__init__()
        self.model = model_instance
        self.predict_args = predict_args
        self.original_print = print # Store original print

    def log_message(self, *args, **kwargs):
        message = " ".join(map(str, args))
        self.progress_signal.emit(-1, message)
        self.original_print("[Thread]", *args, **kwargs) # Also print to console

    def run(self):
        original_print_backup = builtins.print
        builtins.print = self.log_message
        try:
            self.progress_signal.emit(5, "Starting prediction...")
            result = self.model.predict(**self.predict_args)
            self.progress_signal.emit(95, "Prediction core finished.")
            self.result_signal.emit(result)
        except Exception as e:
            self.result_signal.emit(e)
        finally:
            builtins.print = original_print_backup
            self.finished_signal.emit()

# --- Donation Dialog (Complete Code - No changes needed) ---
class DonationDialog(QDialog):
    def __init__(self, qr_code_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Support Development - Donate")
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20); layout.setSpacing(15)
        self.qr_label = QLabel()
        pixmap = QPixmap(qr_code_path)
        if pixmap.isNull():
            self.qr_label.setText("Error: QR Code image not found or invalid.")
            print(f"ERROR: Could not load QR code image from {qr_code_path}")
        else:
            max_size = 350
            if pixmap.width() > max_size or pixmap.height() > max_size:
                pixmap = pixmap.scaled(max_size, max_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.qr_label.setPixmap(pixmap)
            self.qr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        info_label = QLabel("如果您觉得这个工具有用，可以考虑扫描微信二维码支持开发者！感谢！\nIf you find this tool useful, please consider supporting the developer by scanning the WeChat QR code! Thank you!")
        info_label.setAlignment(Qt.AlignmentFlag.AlignCenter); info_label.setWordWrap(True)
        close_button = QPushButton("Close"); close_button.clicked.connect(self.accept)
        layout.addWidget(info_label); layout.addWidget(self.qr_label)
        layout.addWidget(close_button, alignment=Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(self.sizeHint())

# --- Custom Background Widget ---
class BackgroundWidget(QWidget):
    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self.bg_image = QPixmap(image_path)
        if self.bg_image.isNull():
            print(f"Warning: Background image not found at {image_path}")
            self.bg_image = None # Disable background if not found

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.bg_image:
            # Tile or scale the background image
            painter.drawTiledPixmap(self.rect(), self.bg_image)
            # Or scale:
            # target_rect = self.rect()
            # source_rect = self.bg_image.rect()
            # painter.drawPixmap(target_rect, self.bg_image, source_rect)
        else:
            # Fallback gradient background
            gradient = QLinearGradient(0, 0, 0, self.height())
            if self.palette().window().color().lightness() < 128: # Dark mode check
                gradient.setColorAt(0.0, QColor("#3a3a3a"))
                gradient.setColorAt(1.0, QColor("#2a2a2a"))
            else: # Light mode
                gradient.setColorAt(0.0, QColor("#f8f8f8"))
                gradient.setColorAt(1.0, QColor("#e8e8e8"))
            painter.fillRect(self.rect(), QBrush(gradient))
        super().paintEvent(event) # Ensure child widgets are painted

# --- Main GUI Window ---
class FusionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.current_theme = 'light'
        self.setWindowTitle("GeoCAST - Spatiotemporal Fusion Framework") # Use chosen name
        self.setGeometry(100, 100, 750, 850) # Adjusted size for better layout
        self.current_model_params_widgets = {} # Stores param widgets {key: widget}
        self.current_input_widgets = {} # Stores input widgets {internal_key: {'label': QLabel, 'edit': QLineEdit, 'button': QPushButton}}
        self.fusion_thread = None

        # --- Load Icons ---
        script_dir = os.path.dirname(os.path.abspath(__file__))
        icon_dir = os.path.abspath(os.path.join(script_dir, 'icons'))
        self.app_icon_path = os.path.join(icon_dir, 'favicon.ico')
        self.file_icon_path = os.path.join(icon_dir, 'file_open.png')
        self.donate_icon_path = os.path.join(icon_dir, 'donate_icon.png')
        self.wechat_qr_path = os.path.join(icon_dir, 'wechat_qr.png')
        self.background_image_path = os.path.join(script_dir, 'background.png') # Background in gui folder

        if os.path.exists(self.app_icon_path):
            self.setWindowIcon(QIcon(self.app_icon_path))
        else:
            print(f"Warning: App icon not found at {self.app_icon_path}")
        self.file_icon = QIcon(self.file_icon_path) if os.path.exists(self.file_icon_path) else QIcon()
        self.donate_icon = QIcon(self.donate_icon_path) if os.path.exists(self.donate_icon_path) else QIcon()

        # Ensure algorithm implementations are registered
        find_and_register_implementations()

        self.init_ui()
        self.apply_stylesheet() # Apply initial theme

    def init_ui(self):
        # --- Main Layout with Background ---
        self.outer_layout = QVBoxLayout(self)
        self.outer_layout.setContentsMargins(0, 0, 0, 0) # No margins for the outer layout
        self.background_widget = BackgroundWidget(self.background_image_path, self)
        self.main_v_layout = QVBoxLayout(self.background_widget) # Add main layout to background widget
        self.main_v_layout.setContentsMargins(20, 20, 20, 20) # Inner margins
        self.main_v_layout.setSpacing(15)
        self.outer_layout.addWidget(self.background_widget)

        # --- Top Bar ---
        top_bar_frame = QFrame(); top_bar_frame.setObjectName("TopBarFrame")
        top_bar_layout = QHBoxLayout(top_bar_frame); top_bar_layout.setContentsMargins(0,0,0,0)
        self.algo_combo = QComboBox(); self.algo_combo.setObjectName("AlgoCombo")
        self.algo_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.algo_combo.setFont(QFont("Segoe UI", 10)); self.algo_combo.setMinimumHeight(32)
        available_algos = get_available_algorithms()
        for algo_key in available_algos:
             defn = get_algorithm_definition(algo_key)
             display_name = defn.get('display_name', algo_key) if defn else algo_key
             self.algo_combo.addItem(display_name, userData=algo_key)
        self.algo_combo.currentIndexChanged.connect(self.update_ui_for_algorithm)
        self.theme_button = QPushButton("Toggle Dark"); self.theme_button.setObjectName("IconButton")
        self.theme_button.setToolTip("Switch theme"); self.theme_button.setMinimumHeight(32)
        self.theme_button.clicked.connect(self.toggle_theme)
        self.donate_button = QPushButton(" Donate"); self.donate_button.setObjectName("IconButton")
        if not self.donate_icon.isNull(): self.donate_button.setIcon(self.donate_icon)
        self.donate_button.setToolTip("Support the developer!"); self.donate_button.setMinimumHeight(32)
        self.donate_button.clicked.connect(self.show_donation_dialog)
        top_bar_layout.addWidget(QLabel("Algorithm:")); top_bar_layout.addWidget(self.algo_combo)
        top_bar_layout.addStretch(1); top_bar_layout.addWidget(self.theme_button); top_bar_layout.addWidget(self.donate_button)
        self.main_v_layout.addWidget(top_bar_frame)

        # --- Main Content Area (Scrollable) ---
        scroll_area = QScrollArea(); scroll_area.setObjectName("MainScrollArea")
        scroll_area.setWidgetResizable(True); scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_widget = QWidget(); scroll_widget.setObjectName("ScrollWidget")
        self.content_layout = QVBoxLayout(scroll_widget) # Store reference
        self.content_layout.setContentsMargins(0, 10, 0, 10); self.content_layout.setSpacing(15)
        scroll_area.setWidget(scroll_widget)
        self.main_v_layout.addWidget(scroll_area, 1) # Allow scroll area to stretch

        # --- Input Data Section Placeholder ---
        self.data_group = QGroupBox("Input Data"); self.data_group.setObjectName("InputGroup")
        self.data_layout = QGridLayout(); self.data_layout.setHorizontalSpacing(10); self.data_layout.setVerticalSpacing(8)
        self.data_group.setLayout(self.data_layout)
        self.content_layout.addWidget(self.data_group)
        # Add loader type combo here, inputs will be added dynamically
        self.loader_combo = QComboBox(); self.loader_combo.addItems(["NumPy (*.npy)", "GDAL (GeoTIFF etc.)"])
        self.loader_combo.setMinimumHeight(28)
        self.data_layout.addWidget(QLabel("Loader Type:"), 0, 0, Qt.AlignmentFlag.AlignRight)
        self.data_layout.addWidget(self.loader_combo, 0, 1, 1, 3)

        # --- Parameters Section Placeholder ---
        self.params_group = QGroupBox("Algorithm Parameters"); self.params_group.setObjectName("ParamsGroup")
        self.params_layout = QGridLayout(); self.params_layout.setHorizontalSpacing(10); self.params_layout.setVerticalSpacing(8)
        self.params_group.setLayout(self.params_layout)
        self.content_layout.addWidget(self.params_group)

        # --- Output Section ---
        output_group = QGroupBox("Output Settings"); output_group.setObjectName("OutputGroup")
        output_layout = QGridLayout(); output_layout.setHorizontalSpacing(10); output_layout.setVerticalSpacing(8)
        self.output_edit = QLineEdit(); self.output_edit.setMinimumHeight(28); self.output_edit.setPlaceholderText("Enter full output file path...")
        self.output_button = QPushButton(); self.output_button.setMinimumSize(30, 28); self.output_button.setObjectName("BrowseButton")
        if not self.file_icon.isNull(): self.output_button.setIcon(self.file_icon); self.output_button.setIconSize(QSize(16, 16))
        else: self.output_button.setText("...")
        self.output_button.setFixedWidth(40); self.output_button.setToolTip("Browse for Output File Location")
        self.output_button.clicked.connect(self.browse_output_file)
        self.saver_combo = QComboBox(); self.saver_combo.addItems(["NumPy (*.npy)", "GDAL (GeoTIFF)"]); self.saver_combo.setMinimumHeight(28)
        self.clip_check = QCheckBox("Clip Output Values:"); self.clip_check.setChecked(False)
        self.clip_min_widget = QDoubleSpinBox(); self.clip_min_widget.setRange(-1e6, 1e6); self.clip_min_widget.setValue(0.0); self.clip_min_widget.setEnabled(False); self.clip_min_widget.setDecimals(4); self.clip_min_widget.setMinimumHeight(28)
        self.clip_max_widget = QDoubleSpinBox(); self.clip_max_widget.setRange(-1e6, 1e6); self.clip_max_widget.setValue(1.0); self.clip_max_widget.setEnabled(False); self.clip_max_widget.setDecimals(4); self.clip_max_widget.setMinimumHeight(28)
        self.clip_check.toggled.connect(self.clip_min_widget.setEnabled); self.clip_check.toggled.connect(self.clip_max_widget.setEnabled)
        self.validate_check = QCheckBox("Perform Validation (if Truth Target Path is set)"); self.validate_check.setChecked(True)
        # Layout
        output_layout.addWidget(QLabel("Output File Path*:"), 0, 0, Qt.AlignmentFlag.AlignRight); output_layout.addWidget(self.output_edit, 0, 1, 1, 2); output_layout.addWidget(self.output_button, 0, 3)
        output_layout.addWidget(QLabel("Save Format:"), 1, 0, Qt.AlignmentFlag.AlignRight); output_layout.addWidget(self.saver_combo, 1, 1, 1, 3)
        output_layout.addWidget(self.clip_check, 2, 0, Qt.AlignmentFlag.AlignRight)
        clip_layout = QHBoxLayout(); clip_layout.addWidget(QLabel("Min:")); clip_layout.addWidget(self.clip_min_widget); clip_layout.addWidget(QLabel("Max:")); clip_layout.addWidget(self.clip_max_widget); clip_layout.addStretch()
        output_layout.addLayout(clip_layout, 2, 1, 1, 3)
        output_layout.addWidget(self.validate_check, 3, 0, 1, 4) # Validation checkbox
        output_group.setLayout(output_layout)
        self.content_layout.addWidget(output_group)

        # --- Execution Controls ---
        run_frame = QFrame(); run_frame.setObjectName("RunFrame")
        run_layout = QVBoxLayout(run_frame); run_layout.setContentsMargins(10, 15, 10, 15)
        run_hbox = QHBoxLayout(); self.run_button = QPushButton("🚀 Run Fusion"); self.run_button.setObjectName("RunButton")
        self.run_button.clicked.connect(self.run_fusion); self.run_button.setMinimumHeight(45); self.run_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        run_hbox.addWidget(self.run_button) # Button takes available space
        self.progress_bar = QProgressBar(); self.progress_bar.setVisible(False); self.progress_bar.setTextVisible(True); self.progress_bar.setMinimumHeight(25); self.progress_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        run_layout.addLayout(run_hbox); run_layout.addWidget(self.progress_bar)
        self.main_v_layout.addWidget(run_frame) # Add below scroll area

        # --- Log Output ---
        log_group = QGroupBox("Log Output"); log_group.setObjectName("LogGroup")
        log_layout = QVBoxLayout(); self.log_output = QTextEdit(); self.log_output.setReadOnly(True); self.log_output.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.log_output.setFixedHeight(180); log_layout.addWidget(self.log_output)
        log_group.setLayout(log_layout)
        self.main_v_layout.addWidget(log_group)

        # Initial UI population
        self.update_ui_for_algorithm()

    def apply_stylesheet(self, theme='light'):
        """Applies the selected theme stylesheet."""
        if theme == 'dark':
            try:
                # Load base dark style
                dark_stylesheet = qdarkstyle.load_stylesheet(qt_api='pyqt6')
                # Add custom styles
                custom_dark_qss = """
                    QWidget { font-size: 9pt; }
                    QGroupBox {
                        font-weight: bold;
                        border: 1px solid #555;
                        border-radius: 8px;
                        margin-top: 10px;
                        padding: 10px 5px 5px 5px;
                    }
                    QGroupBox::title {
                        subcontrol-origin: margin;
                        subcontrol-position: top left;
                        padding: 0 5px;
                        left: 10px;
                        color: #bbb;
                    }
                    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                        border-radius: 4px;
                        padding: 4px 6px;
                        min-height: 26px; /* Ensure consistent height */
                    }
                    QPushButton#RunButton {
                        font-size: 11pt;
                        font-weight: bold;
                        padding: 10px;
                        border-radius: 6px;
                        background-color: #5cb85c; /* Green */
                        color: white;
                        border: none;
                    }
                    QPushButton#RunButton:hover { background-color: #4cae4c; }
                    QPushButton#RunButton:disabled { background-color: #5a5a5a; color: #888; }
                    QPushButton#IconButton, QPushButton#BrowseButton {
                         padding: 4px; border-radius: 4px; min-width: 30px;
                    }
                    QProgressBar {
                        border: 1px solid #555;
                        border-radius: 5px;
                        text-align: center;
                        color: #ccc;
                        background-color: #3a3a3a;
                    }
                    QProgressBar::chunk {
                        background-color: #5cb85c;
                        border-radius: 4px;
                        margin: 1px;
                    }
                    QTextEdit {
                        background-color: #2a2a2a;
                        color: #cccccc;
                        font-family: Consolas, Courier New, monospace;
                        border: 1px solid #444;
                        border-radius: 4px;
                    }
                    QScrollArea#MainScrollArea { border: none; }
                    QWidget#ScrollWidget { background-color: transparent; } /* Make scroll widget transparent */
                    QFrame#RunFrame { border: 1px solid #555; border-radius: 8px; }
                """
                self.setStyleSheet(dark_stylesheet + custom_dark_qss)
            except Exception as e:
                print(f"Warning: Failed to apply dark style: {e}. Using default.")
                self.setStyleSheet("")
        else: # Light theme
            # Reset to default Qt style + custom light QSS
            light_qss = """
                 QWidget { font-size: 9pt; }
                 QGroupBox {
                     font-weight: bold;
                     border: 1px solid #ccc;
                     border-radius: 8px;
                     margin-top: 10px;
                     padding: 10px 5px 5px 5px;
                 }
                 QGroupBox::title {
                     subcontrol-origin: margin;
                     subcontrol-position: top left;
                     padding: 0 5px;
                     left: 10px;
                 }
                 QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                     border: 1px solid #ccc;
                     border-radius: 4px;
                     padding: 4px 6px;
                     min-height: 26px;
                 }
                 QPushButton#RunButton {
                     font-size: 11pt;
                     font-weight: bold;
                     padding: 10px;
                     border-radius: 6px;
                     background-color: #4CAF50; /* Green */
                     color: white;
                     border: none;
                 }
                 QPushButton#RunButton:hover { background-color: #45a049; }
                 QPushButton#RunButton:disabled { background-color: #e0e0e0; color: #a0a0a0; }
                 QPushButton#IconButton, QPushButton#BrowseButton {
                      padding: 4px; border-radius: 4px; min-width: 30px;
                 }
                 QProgressBar {
                     border: 1px solid #bbb;
                     border-radius: 5px;
                     text-align: center;
                     color: #333;
                 }
                 QProgressBar::chunk {
                     background-color: #4CAF50;
                     border-radius: 4px;
                     margin: 1px;
                 }
                 QTextEdit {
                     background-color: #ffffff;
                     font-family: Consolas, Courier New, monospace;
                     border: 1px solid #ccc;
                     border-radius: 4px;
                 }
                 QScrollArea#MainScrollArea { border: none; }
                 QWidget#ScrollWidget { background-color: transparent; }
                 QFrame#RunFrame { border: 1px solid #ccc; border-radius: 8px; }
             """
            self.setStyleSheet(light_qss)
        self.current_theme = theme

    def toggle_theme(self):
        if self.current_theme == 'light': self.apply_stylesheet('dark'); self.theme_button.setText("Toggle Light")
        else: self.apply_stylesheet('light'); self.theme_button.setText("Toggle Dark")

    def show_donation_dialog(self):
        if not os.path.exists(self.wechat_qr_path):
            QMessageBox.warning(self, "QR Code Missing", f"Donation QR code image not found at:\n{self.wechat_qr_path}")
            return
        dialog = DonationDialog(self.wechat_qr_path, self); dialog.exec()

    def browse_file(self, internal_key):
        loader_text = self.loader_combo.currentText()
        if "NumPy" in loader_text: filter_str = "NumPy Array (*.npy)"
        elif "GDAL" in loader_text: filter_str = "GDAL Raster Files (*.tif *.tiff *.img *.dat);;All Files (*)"
        else: filter_str = "All Files (*)"
        # Use the label text for the dialog title
        dialog_title = f"Select File for {self.path_labels[internal_key].text().replace(':','').replace('*','')}"
        filepath, _ = QFileDialog.getOpenFileName(self, dialog_title, "", filter_str)
        if filepath: self.path_edits[internal_key].setText(filepath)

    def browse_output_file(self):
        saver_text = self.saver_combo.currentText()
        if "NumPy" in saver_text: filter_str = "NumPy Array (*.npy)"
        elif "GDAL" in saver_text: filter_str = "GeoTIFF (*.tif)"
        else: filter_str = "All Files (*)"
        filepath, _ = QFileDialog.getSaveFileName(self, "Select Output File", "", filter_str)
        if filepath:
            if "NumPy" in saver_text and not filepath.lower().endswith(".npy"): filepath += ".npy"
            elif "GDAL" in saver_text and not filepath.lower().endswith(".tif"): filepath += ".tif"
            self.output_edit.setText(filepath)

    def _clear_layout(self, layout):
        """Safely clears all items from a layout."""
        if layout is None:
            return
        # Iterate backwards to avoid index issues while removing
        for i in reversed(range(layout.count())):
            item = layout.itemAt(i)
            if item is not None:
                widget = item.widget()
                if widget is not None:
                    # Remove widget from layout first, then schedule deletion
                    layout.removeWidget(widget)
                    widget.deleteLater()
                else:
                    sub_layout = item.layout()
                    if sub_layout is not None:
                        # Recursively clear sub-layout BEFORE removing it
                        self._clear_layout(sub_layout)
                        # Remove the layout item itself
                        layout.removeItem(item)

    def update_ui_for_algorithm(self):
        # Get selected algorithm key from combo box user data
        algo_key = self.algo_combo.currentData()
        if not algo_key:
            if self.algo_combo.count() > 0:
                algo_key = self.algo_combo.itemData(0)
            else:
                self.log_output.append("ERROR: No algorithms available."); return
        # Avoid logging if it's the initial call before UI is fully ready
        # if hasattr(self, 'log_output'): self.log_output.append(f"Selected Algorithm: {algo_key}")

        # --- Clear previous dynamic widgets ---
        # Use the safer clearing method
        self._clear_layout(self.data_layout)
        self._clear_layout(self.params_layout)
        self.current_model_params_widgets = {}
        self.current_input_widgets = {}

        # --- Re-add Loader Type ---
        # Ensure widgets exist before adding
        if not hasattr(self, 'loader_combo'): return  # Prevent error during init
        self.data_layout.addWidget(QLabel("Loader Type:"), 0, 0, Qt.AlignmentFlag.AlignRight)
        self.data_layout.addWidget(self.loader_combo, 0, 1, 1, 3)

        # --- Get Algorithm Definition ---
        defn = get_algorithm_definition(algo_key)
        if not defn:
            if hasattr(self, 'log_output'): self.log_output.append(
                f"ERROR: Definition not found for algorithm '{algo_key}'.")
            return

        # --- Dynamically Add Input Path Fields ---
        required_inputs = defn.get('inputs', {}).get('required', {})
        optional_inputs = defn.get('inputs', {}).get('optional', {})
        all_inputs = {**required_inputs, **optional_inputs}
        row = 1  # Start after loader type

        for yaml_key, description in all_inputs.items():
            is_required = yaml_key in required_inputs
            label_text = f"{description.replace(':', '')}*:" if is_required else f"{description.replace(':', '')} (Optional):"
            label = QLabel(label_text);
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            edit = QLineEdit();
            edit.setMinimumHeight(28);
            edit.setPlaceholderText(f"Path to {yaml_key}...")
            button = QPushButton();
            button.setMinimumSize(30, 28);
            button.setObjectName("BrowseButton")
            if not self.file_icon.isNull():
                button.setIcon(self.file_icon); button.setIconSize(QSize(16, 16))
            else:
                button.setText("...")
            button.setFixedWidth(40);
            button.setToolTip(f"Browse for {yaml_key}")
            button.clicked.connect(lambda checked=False, k=yaml_key: self.browse_dynamic_file(k))

            self.data_layout.addWidget(label, row, 0)
            self.data_layout.addWidget(edit, row, 1, 1, 2)
            self.data_layout.addWidget(button, row, 3)
            self.current_input_widgets[yaml_key] = {'label': label, 'edit': edit, 'button': button}
            row += 1
        # Add a spacer at the bottom of the data layout to push items up
        self.data_layout.addItem(QSpacerItem(20, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding), row, 0,
                                 1, 4)

        # --- Dynamically Add Algorithm Parameters ---
        parameters = defn.get('parameters', {})
        row = 0  # Reset row for parameter layout
        for param_key, props in parameters.items():
            # ... (parameter widget creation logic remains the same) ...
            param_type = props.get('type', 'str').lower()
            label_text = props.get('description', param_key) + ":"
            default_val = props.get('default')
            min_val = props.get('min');
            max_val = props.get('max');
            step = props.get('step')
            decimals = props.get('decimals');
            choices = props.get('choices')
            widget_class = None
            if param_type == 'int':
                widget_class = QSpinBox
            elif param_type == 'float':
                widget_class = QDoubleSpinBox
            elif param_type == 'bool':
                widget_class = QCheckBox; label_text = label_text.replace(':', '')
            elif param_type == 'choice' and choices:
                widget_class = QComboBox
            else:
                widget_class = QLineEdit
            self.add_param_widget(param_key, label_text, widget_class, row,
                                  min_val, max_val, step, decimals, default_val, choices)
            row += 1
        # Add a spacer at the bottom of the params layout
        self.params_layout.addItem(QSpacerItem(20, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding), row,
                                   0, 1, 2)

    def browse_dynamic_file(self, yaml_key):
        """Handles browsing for dynamically added input fields."""
        loader_text = self.loader_combo.currentText()
        if "NumPy" in loader_text: filter_str = "NumPy Array (*.npy)"
        elif "GDAL" in loader_text: filter_str = "GDAL Raster Files (*.tif *.tiff *.img *.dat);;All Files (*)"
        else: filter_str = "All Files (*)"
        dialog_title = f"Select File for {yaml_key}"
        filepath, _ = QFileDialog.getOpenFileName(self, dialog_title, "", filter_str)
        if filepath:
            if yaml_key in self.current_input_widgets:
                self.current_input_widgets[yaml_key]['edit'].setText(filepath)
            else:
                print(f"Warning: Could not find input widget for key '{yaml_key}' during browse.")

    def add_param_widget(self, key, label_text, widget_type, row, min_val=None, max_val=None, step=None, decimals=None, default=None, choices=None):
        # ... (Logic remains the same as previous version) ...
        label = QLabel(label_text); label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widget = widget_type(); widget.setMinimumHeight(28)
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            if min_val is not None: widget.setMinimum(min_val)
            if max_val is not None: widget.setMaximum(max_val)
            if step is not None: widget.setSingleStep(step)
            if isinstance(widget, QDoubleSpinBox) and decimals is not None: widget.setDecimals(decimals)
            if default is not None: widget.setValue(default)
        elif isinstance(widget, QCheckBox):
            label.setVisible(False); widget.setText(label_text)
            if default is not None: widget.setChecked(bool(default))
        elif isinstance(widget, QComboBox):
            if choices: widget.addItems(choices)
            if default is not None and default in choices: widget.setCurrentText(default)
        elif isinstance(widget, QLineEdit):
            if default is not None: widget.setText(str(default))
        if label.isVisible(): self.params_layout.addWidget(label, row, 0)
        self.params_layout.addWidget(widget, row, 1)
        self.current_model_params_widgets[key] = widget # Store widget


    def get_parameters(self):
        # ... (Logic remains the same) ...
        params = {}
        for key, widget in self.current_model_params_widgets.items():
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)): params[key] = widget.value()
            elif isinstance(widget, QCheckBox): params[key] = widget.isChecked()
            elif isinstance(widget, QComboBox): params[key] = widget.currentText()
            elif isinstance(widget, QLineEdit): params[key] = widget.text() # Get text
        return params


    def get_paths_from_ui(self):
        """Gets paths from the dynamically generated UI input fields."""
        paths = {}
        for yaml_key, widgets in self.current_input_widgets.items():
            path = widgets['edit'].text().strip()
            if path: # Only include if path is not empty
                paths[yaml_key] = path
        return paths

    def run_fusion(self):
        if self.fusion_thread and self.fusion_thread.isRunning():
            QMessageBox.warning(self, "Busy", "Fusion process is already running.")
            return

        self.log_output.clear(); self.log_output.append("Starting fusion process...")
        self.progress_bar.setVisible(True); self.progress_bar.setRange(0, 0); self.progress_bar.setFormat("Running...")
        self.run_button.setEnabled(False); self.run_button.setText("Running...")

        try:
            algo_key = self.algo_combo.currentData()
            params = self.get_parameters()
            paths = self.get_paths_from_ui() # Get paths directly from current UI state
            output_path = self.output_edit.text().strip()
            loader_type = "numpy" if "NumPy" in self.loader_combo.currentText() else "gdal"
            save_type = "numpy" if "NumPy" in self.saver_combo.currentText() else "gdal"
            validate = self.validate_check.isChecked()
            do_clip = self.clip_check.isChecked()
            clip_min = self.clip_min_widget.value() if do_clip else None
            clip_max = self.clip_max_widget.value() if do_clip else None

            if not output_path: raise ValueError("Output path cannot be empty.")
            if not algo_key: raise ValueError("No algorithm selected.")

            # --- Basic path validation based on YAML ---
            defn = get_algorithm_definition(algo_key)
            required_yaml_keys = list(defn.get('inputs', {}).get('required', {}).keys())
            missing_req_paths = [req for req in required_yaml_keys if req not in paths]
            if missing_req_paths:
                raise ValueError(f"Missing required input paths for {algo_key}: {', '.join(missing_req_paths)}")
            if validate and 'target' not in paths:
                self.log_output.append("Warning: Validation checked, but no Truth Target Path provided. Skipping validation.")
                validate = False

            # --- Instantiate Model ---
            # Assume 'cuda_v1' is the primary version for now
            # TODO: Add version selection to GUI if multiple versions exist
            version = 'cuda_v1'
            available_versions = get_available_versions(algo_key)
            if not available_versions: raise ValueError(f"No implementation versions found for algorithm '{algo_key}'.")
            if version not in available_versions: version = available_versions[0] # Fallback to first available

            model = create_model_instance(algo_key, version, params, verbose=True)
            model.clip_output = do_clip
            model.clip_min_val = clip_min if clip_min is not None else -np.inf
            model.clip_max_val = clip_max if clip_max is not None else np.inf

            # --- Prepare predict arguments ---
            # The model's predict method expects keys matching the YAML definition
            predict_args = paths.copy() # Has keys like 'F_t0', 'mask_t0' etc.
            predict_args['output_path'] = output_path
            predict_args['loader_type'] = loader_type
            predict_args['save_type'] = save_type
            predict_args['validate'] = validate

            # --- Run in Thread ---
            self.fusion_thread = FusionThread(model, predict_args) # Pass predict args directly
            self.fusion_thread.progress_signal.connect(self.update_progress)
            self.fusion_thread.result_signal.connect(self.on_fusion_complete)
            self.fusion_thread.finished_signal.connect(self.on_thread_finished)
            self.fusion_thread.start()

        except ValueError as ve:
            QMessageBox.warning(self, "Input Error", str(ve))
            self.log_output.append(f"Error: {ve}")
            self.progress_bar.setVisible(False); self.run_button.setEnabled(True); self.run_button.setText("Run Fusion")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An unexpected error occurred: {e}\n{traceback.format_exc()}")
            self.log_output.append(f"Unexpected Error: {e}\n{traceback.format_exc()}")
            self.progress_bar.setVisible(False); self.run_button.setEnabled(True); self.run_button.setText("Run Fusion")


    def update_progress(self, value, message):
        if message: self.log_output.append(message)
        if value >= 0:
            self.progress_bar.setRange(0, 100); self.progress_bar.setValue(value)
            self.progress_bar.setFormat(f"{message} ({value}%)")
        else:
            self.progress_bar.setRange(0, 0) # Indeterminate
            self.progress_bar.setFormat(message)


    def on_fusion_complete(self, result_or_exception):
        if isinstance(result_or_exception, Exception):
            error_message = f"Fusion failed: {result_or_exception}"
            self.log_output.append(error_message)
            QMessageBox.critical(self, "Fusion Error", f"Fusion process failed.\nSee log for details.\nError: {result_or_exception}")
        else:
            self.log_output.append("Fusion process completed successfully.")
            QMessageBox.information(self, "Success", "Fusion process completed successfully!")
        self.progress_bar.setRange(0, 100); self.progress_bar.setValue(100) # Show completion
        self.progress_bar.setFormat("Finished")


    def on_thread_finished(self):
        # Use QTimer to hide progress bar slightly later, ensuring message update is visible
        QTimer.singleShot(1500, lambda: self.progress_bar.setVisible(False))
        self.run_button.setEnabled(True)
        self.run_button.setText("Run Fusion")
        self.fusion_thread = None