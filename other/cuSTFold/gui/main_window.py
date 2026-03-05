# spatiotemporal_fusion/gui/main_window.py
import sys
import os
import traceback
import builtins
import qdarkstyle # Import dark style library
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QScrollArea,
                             QGridLayout, QLabel, QLineEdit, QPushButton, QComboBox, QFrame,
                             QFileDialog, QCheckBox, QGroupBox, QSpinBox, QSizePolicy,
                             QDoubleSpinBox, QTextEdit, QProgressBar, QMessageBox, QDialog,
                             QSpacerItem)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QSize
from PyQt6.QtGui import QIcon, QPixmap, QFont, QPalette, QColor

# Import models and utils using relative paths
from ..models import (create_model_instance, get_available_algorithms,
                      get_available_versions, find_and_register_implementations)
from ..utils.config_parser import get_algorithm_definition
from .. import config_global as cfg # Import global config

# --- Worker Thread (Complete Code - No changes needed from previous version) ---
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

# --- Donation Dialog ---
class DonationDialog(QDialog):
    def __init__(self, qr_code_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Support Development - Donate")
        self.setModal(True) # Block interaction with main window

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        self.qr_label = QLabel()
        pixmap = QPixmap(qr_code_path)
        if pixmap.isNull():
            self.qr_label.setText("Error: QR Code image not found or invalid.")
            print(f"ERROR: Could not load QR code image from {qr_code_path}")
        else:
            # Scale pixmap if too large, maintaining aspect ratio
            max_size = 350
            if pixmap.width() > max_size or pixmap.height() > max_size:
                pixmap = pixmap.scaled(max_size, max_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.qr_label.setPixmap(pixmap)
            self.qr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        info_label = QLabel("如果您觉得这个工具有用，可以考虑扫描微信二维码支持开发者！感谢！\nIf you find this tool useful, please consider supporting the developer by scanning the WeChat QR code! Thank you!")
        info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info_label.setWordWrap(True)

        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)

        layout.addWidget(info_label)
        layout.addWidget(self.qr_label)
        layout.addWidget(close_button, alignment=Qt.AlignmentFlag.AlignCenter)

        self.setFixedSize(self.sizeHint()) # Adjust dialog size to content

# --- Main GUI Window ---
class FusionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.current_theme = 'light' # Track current theme
        self.setWindowTitle("Spatiotemporal Fusion Framework")
        self.setGeometry(100, 100, 950, 800) # Adjusted size
        self.current_model_params = {}
        self.fusion_thread = None

        # --- Load Icons ---
        script_dir = os.path.dirname(os.path.abspath(__file__))
        icon_dir = os.path.abspath(os.path.join(script_dir, '..', '..', 'icons'))
        self.app_icon_path = os.path.join(icon_dir, 'app_icon.png')
        self.file_icon_path = os.path.join(icon_dir, 'file_open.png')
        self.donate_icon_path = os.path.join(icon_dir, 'donate_icon.png') # Optional donate icon
        self.wechat_qr_path = os.path.join(icon_dir, 'wechat_qr.png') # Your QR code image

        if os.path.exists(self.app_icon_path): self.setWindowIcon(QIcon(self.app_icon_path))
        else: print(f"Warning: App icon not found at {self.app_icon_path}")
        self.file_icon = QIcon(self.file_icon_path) if os.path.exists(self.file_icon_path) else QIcon()
        self.donate_icon = QIcon(self.donate_icon_path) if os.path.exists(self.donate_icon_path) else QIcon()

        # Ensure algorithm implementations are registered
        find_and_register_implementations()

        self.init_ui()
        self.apply_stylesheet() # Apply initial (light) theme

    def init_ui(self):
        # Use a main vertical layout
        self.main_v_layout = QVBoxLayout(self)
        self.main_v_layout.setContentsMargins(15, 15, 15, 15)
        self.main_v_layout.setSpacing(15)

        # --- Top Bar (Algorithm, Theme, Donate) ---
        top_bar_layout = QHBoxLayout()
        top_bar_layout.setSpacing(10)

        # Algorithm Selection
        self.algo_combo = QComboBox()
        self.algo_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.algo_combo.setFont(QFont("Segoe UI", 10))
        self.algo_combo.setMinimumHeight(30)
        available_algos = get_available_algorithms()
        for algo_key in available_algos:
             defn = get_algorithm_definition(algo_key)
             display_name = defn.get('display_name', algo_key) if defn else algo_key
             self.algo_combo.addItem(display_name, userData=algo_key) # Store key in userData
        self.algo_combo.currentIndexChanged.connect(self.update_ui_for_algorithm)

        # Theme Toggle Button
        self.theme_button = QPushButton("Toggle Dark Mode")
        self.theme_button.setToolTip("Switch between light and dark themes")
        self.theme_button.setMinimumHeight(30)
        self.theme_button.clicked.connect(self.toggle_theme)

        # Donate Button
        self.donate_button = QPushButton(" Donate")
        if not self.donate_icon.isNull(): self.donate_button.setIcon(self.donate_icon)
        self.donate_button.setToolTip("Support the developer!")
        self.donate_button.setMinimumHeight(30)
        self.donate_button.clicked.connect(self.show_donation_dialog)

        top_bar_layout.addWidget(QLabel("Algorithm:"))
        top_bar_layout.addWidget(self.algo_combo)
        top_bar_layout.addStretch(1) # Push buttons to the right
        top_bar_layout.addWidget(self.theme_button)
        top_bar_layout.addWidget(self.donate_button)
        self.main_v_layout.addLayout(top_bar_layout)

        # --- Main Content Area (Scrollable) ---
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame) # Remove scroll area border
        scroll_widget = QWidget() # Widget to hold the main sections
        content_layout = QVBoxLayout(scroll_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(15)
        scroll_area.setWidget(scroll_widget)
        self.main_v_layout.addWidget(scroll_area) # Add scroll area to main layout

        # --- Input Data Section ---
        data_group = QGroupBox("Input Data")
        data_group.setObjectName("InputGroup") # For styling
        data_layout = QGridLayout()
        data_layout.setHorizontalSpacing(10); data_layout.setVerticalSpacing(8)
        self.loader_combo = QComboBox(); self.loader_combo.addItems(["NumPy (*.npy)", "GDAL (GeoTIFF etc.)"])
        self.loader_combo.setMinimumHeight(28)
        data_layout.addWidget(QLabel("Loader Type:"), 0, 0, Qt.AlignmentFlag.AlignRight)
        data_layout.addWidget(self.loader_combo, 0, 1, 1, 3) # Span 3 columns

        self.path_edits = {}
        self.path_labels = {}
        # Define all possible inputs with unique keys for mapping
        input_keys_map = OrderedDict([
            ('fine_ref1', ('F_t0 / F_t1 / F_tb', 'Fine Ref 1 Path:')),
            ('coarse_ref1', ('C_t0 / C_t1 / C_tb', 'Coarse Ref 1 Path:')),
            ('fine_ref2', ('F_t2', 'Fine Ref 2 Path (ESTARFM):')),
            ('coarse_ref2', ('C_t2', 'Coarse Ref 2 Path (ESTARFM):')),
            ('coarse_target', ('C_t1_pred / C_tp', 'Coarse Target Path:')),
            ('mask_ref1', ('mask_t0', 'Mask Ref 1 Path (Optional):')),
            ('mask_target', ('mask_t1', 'Mask Target Path (Optional):')),
            ('mask_ref2', ('mask_t2', 'Mask Ref 2 Path (Optional):')),
            ('truth_target', ('target', 'Truth Target Path (Optional for Validation):'))
        ])

        row = 1
        for key, (ui_key, label_text) in input_keys_map.items():
            label = QLabel(label_text); label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            edit = QLineEdit(); edit.setMinimumHeight(28)
            button = QPushButton(); button.setMinimumSize(30, 28)
            if not self.file_icon.isNull(): button.setIcon(self.file_icon); button.setIconSize(QSize(16, 16))
            else: button.setText("...")
            button.setFixedWidth(40); button.setToolTip(f"Browse for {label_text.replace(':','')}")
            button.clicked.connect(lambda checked=False, k=key: self.browse_file(k)) # Use internal key

            data_layout.addWidget(label, row, 0)
            data_layout.addWidget(edit, row, 1, 1, 2) # Span 2 columns
            data_layout.addWidget(button, row, 3)
            self.path_edits[key] = edit # Store by internal key
            self.path_labels[key] = label
            row += 1
        data_group.setLayout(data_layout)
        content_layout.addWidget(data_group) # Add to scroll area content

        # --- Parameters Section ---
        self.params_group = QGroupBox("Algorithm Parameters")
        self.params_layout = QGridLayout()
        self.params_layout.setHorizontalSpacing(10); self.params_layout.setVerticalSpacing(8)
        self.params_group.setLayout(self.params_layout)
        content_layout.addWidget(self.params_group)

        # --- Output Section ---
        output_group = QGroupBox("Output Settings")
        output_layout = QGridLayout()
        output_layout.setHorizontalSpacing(10); output_layout.setVerticalSpacing(8)
        self.output_edit = QLineEdit(); self.output_edit.setMinimumHeight(28)
        self.output_button = QPushButton(); self.output_button.setMinimumSize(30, 28)
        if not self.file_icon.isNull(): self.output_button.setIcon(self.file_icon); self.output_button.setIconSize(QSize(16, 16))
        else: self.output_button.setText("...")
        self.output_button.setFixedWidth(40); self.output_button.setToolTip("Browse for Output File Location")
        self.output_button.clicked.connect(self.browse_output_file)
        self.saver_combo = QComboBox(); self.saver_combo.addItems(["NumPy (*.npy)", "GDAL (GeoTIFF)"])
        self.saver_combo.setMinimumHeight(28)
        # Clipping Widgets
        self.clip_check = QCheckBox("Clip Output Values:"); self.clip_check.setChecked(False)
        self.clip_min_widget = QDoubleSpinBox(); self.clip_min_widget.setRange(-1e6, 1e6); self.clip_min_widget.setValue(0.0); self.clip_min_widget.setEnabled(False); self.clip_min_widget.setDecimals(4); self.clip_min_widget.setMinimumHeight(28)
        self.clip_max_widget = QDoubleSpinBox(); self.clip_max_widget.setRange(-1e6, 1e6); self.clip_max_widget.setValue(1.0); self.clip_max_widget.setEnabled(False); self.clip_max_widget.setDecimals(4); self.clip_max_widget.setMinimumHeight(28)
        self.clip_check.toggled.connect(self.clip_min_widget.setEnabled); self.clip_check.toggled.connect(self.clip_max_widget.setEnabled)
        # Layout
        output_layout.addWidget(QLabel("Output File Path:"), 0, 0, Qt.AlignmentFlag.AlignRight)
        output_layout.addWidget(self.output_edit, 0, 1, 1, 2); output_layout.addWidget(self.output_button, 0, 3)
        output_layout.addWidget(QLabel("Save Format:"), 1, 0, Qt.AlignmentFlag.AlignRight)
        output_layout.addWidget(self.saver_combo, 1, 1, 1, 3)
        output_layout.addWidget(self.clip_check, 2, 0, Qt.AlignmentFlag.AlignRight)
        clip_layout = QHBoxLayout(); clip_layout.addWidget(QLabel("Min:")); clip_layout.addWidget(self.clip_min_widget)
        clip_layout.addWidget(QLabel("Max:")); clip_layout.addWidget(self.clip_max_widget); clip_layout.addStretch()
        output_layout.addLayout(clip_layout, 2, 1, 1, 3)
        output_group.setLayout(output_layout)
        content_layout.addWidget(output_group)

        # --- Validation Section ---
        validation_group = QGroupBox("Validation")
        validation_layout = QHBoxLayout()
        self.validate_check = QCheckBox("Perform Validation (if Truth Target Path is set)")
        self.validate_check.setChecked(True)
        validation_layout.addWidget(self.validate_check)
        validation_group.setLayout(validation_layout)
        content_layout.addWidget(validation_group)

        # --- Execution Controls (Outside Scroll Area) ---
        run_frame = QFrame() # Use a frame for better visual separation
        run_frame.setFrameShape(QFrame.Shape.StyledPanel)
        run_layout = QVBoxLayout(run_frame)
        run_layout.setContentsMargins(10, 10, 10, 10)
        run_hbox = QHBoxLayout()
        self.run_button = QPushButton("Run Fusion"); self.run_button.setObjectName("RunButton") # For styling
        self.run_button.clicked.connect(self.run_fusion); self.run_button.setMinimumHeight(40)
        run_hbox.addStretch(); run_hbox.addWidget(self.run_button); run_hbox.addStretch()
        self.progress_bar = QProgressBar(); self.progress_bar.setVisible(False); self.progress_bar.setTextVisible(False)
        run_layout.addLayout(run_hbox); run_layout.addWidget(self.progress_bar)
        self.main_v_layout.addWidget(run_frame)

        # --- Log Output (Outside Scroll Area) ---
        log_group = QGroupBox("Log Output")
        log_layout = QVBoxLayout()
        self.log_output = QTextEdit(); self.log_output.setReadOnly(True); self.log_output.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.log_output.setFixedHeight(150) # Fixed height for log
        log_layout.addWidget(self.log_output)
        log_group.setLayout(log_layout)
        self.main_v_layout.addWidget(log_group)

        # Initial UI setup
        self.update_ui_for_algorithm()

    def apply_stylesheet(self, theme='light'):
        """Applies the selected theme stylesheet."""
        if theme == 'dark':
            try:
                self.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyqt6'))
                self.log_output.setStyleSheet("QTextEdit { background-color: #2a2a2a; color: #cccccc; font-family: Consolas, Courier New, monospace; border: 1px solid #444; }") # Custom log style for dark
            except Exception as e:
                print(f"Warning: Failed to apply dark style: {e}. Using default.")
                self.setStyleSheet("") # Fallback to default
        else: # Light theme (default Qt style or custom light QSS)
            self.setStyleSheet("") # Reset to default Qt style
            self.log_output.setStyleSheet("QTextEdit { background-color: #f0f0f0; font-family: Consolas, Courier New, monospace; border: 1px solid #cccccc; }") # Custom log style for light
        self.current_theme = theme

    def toggle_theme(self):
        """Switches between light and dark themes."""
        if self.current_theme == 'light':
            self.apply_stylesheet('dark')
            self.theme_button.setText("Toggle Light Mode")
        else:
            self.apply_stylesheet('light')
            self.theme_button.setText("Toggle Dark Mode")

    def show_donation_dialog(self):
        """Displays the donation QR code dialog."""
        if not os.path.exists(self.wechat_qr_path):
            QMessageBox.warning(self, "QR Code Missing", f"Donation QR code image not found at:\n{self.wechat_qr_path}")
            return
        dialog = DonationDialog(self.wechat_qr_path, self)
        dialog.exec()

    def browse_file(self, internal_key):
        # ... (browse_file logic remains the same, uses internal_key) ...
        loader_text = self.loader_combo.currentText()
        if "NumPy" in loader_text: filter_str = "NumPy Array (*.npy)"
        elif "GDAL" in loader_text: filter_str = "GDAL Raster Files (*.tif *.tiff *.img *.dat);;All Files (*)"
        else: filter_str = "All Files (*)"
        filepath, _ = QFileDialog.getOpenFileName(self, f"Select File for {internal_key}", "", filter_str)
        if filepath: self.path_edits[internal_key].setText(filepath)


    def browse_output_file(self):
        # ... (browse_output_file logic remains the same) ...
        saver_text = self.saver_combo.currentText()
        if "NumPy" in saver_text: filter_str = "NumPy Array (*.npy)"
        elif "GDAL" in saver_text: filter_str = "GeoTIFF (*.tif)"
        else: filter_str = "All Files (*)"
        filepath, _ = QFileDialog.getSaveFileName(self, "Select Output File", "", filter_str)
        if filepath:
            if "NumPy" in saver_text and not filepath.lower().endswith(".npy"): filepath += ".npy"
            elif "GDAL" in saver_text and not filepath.lower().endswith(".tif"): filepath += ".tif"
            self.output_edit.setText(filepath)


    def update_ui_for_algorithm(self):
        # Get selected algorithm key from combo box user data
        algo_key = self.algo_combo.currentData()
        if not algo_key: # Handle initial state or error
             if self.algo_combo.count() > 0:
                 algo_key = self.algo_combo.itemData(0) # Default to first item's key
             else:
                 self.log_output.append("ERROR: No algorithms available.")
                 return
        self.log_output.append(f"Selected Algorithm: {algo_key}")

        # --- Clear previous parameters ---
        for i in reversed(range(self.params_layout.count())):
            item = self.params_layout.itemAt(i)
            if item:
                widget = item.widget()
                if widget: widget.deleteLater()
                else: # If it's a layout, clear it recursively (though unlikely here)
                     layout_item = self.params_layout.takeAt(i)
                     if layout_item:
                         # Proper layout clearing might be needed if nested layouts are used
                         pass
        self.current_model_params = {}

        # --- Get Algorithm Definition ---
        defn = get_algorithm_definition(algo_key)
        if not defn:
            self.log_output.append(f"ERROR: Definition not found for algorithm '{algo_key}'.")
            # Hide all optional inputs and params
            for key, label in self.path_labels.items(): label.setVisible(False); self.path_edits[key].setVisible(False)
            return

        # --- Show/Hide Input Paths based on YAML ---
        required_inputs = defn.get('inputs', {}).get('required', {})
        optional_inputs = defn.get('inputs', {}).get('optional', {})

        # Map internal keys back to UI keys/labels for showing/hiding
        # This mapping needs to be consistent with init_ui
        key_ui_map = { # Internal Key -> UI Key Fragment
            'fine_ref1': 'Fine Ref 1', 'coarse_ref1': 'Coarse Ref 1',
            'fine_ref2': 'Fine Ref 2', 'coarse_ref2': 'Coarse Ref 2',
            'coarse_target': 'Coarse Target',
            'mask_ref1': 'Mask Ref 1', 'mask_target': 'Mask Target',
            'mask_ref2': 'Mask Ref 2', 'truth_target': 'Truth Target'
        }
        # Map YAML input keys (e.g., F_t0) to internal keys
        yaml_to_internal_map = { # YAML Key -> Internal Key
            'F_t0': 'fine_ref1', 'F_t1': 'fine_ref1', 'F_tb': 'fine_ref1',
            'C_t0': 'coarse_ref1', 'C_t1': 'coarse_ref1', 'C_tb': 'coarse_ref1',
            'F_t2': 'fine_ref2', 'C_t2': 'coarse_ref2',
            'C_t1_pred': 'coarse_target', 'C_tp': 'coarse_target',
            'mask_t0': 'mask_ref1', 'mask_ref': 'mask_ref1',
            'mask_t1': 'mask_target', 'mask_target': 'mask_target', 'mask_tp': 'mask_target',
            'mask_t2': 'mask_ref2',
            'target': 'truth_target'
        }

        visible_internal_keys = set()
        for yaml_key in required_inputs:
            internal_key = yaml_to_internal_map.get(yaml_key)
            if internal_key: visible_internal_keys.add(internal_key)
        for yaml_key in optional_inputs:
            internal_key = yaml_to_internal_map.get(yaml_key)
            if internal_key: visible_internal_keys.add(internal_key)

        for internal_key, label in self.path_labels.items():
            is_visible = internal_key in visible_internal_keys
            label.setVisible(is_visible)
            self.path_edits[internal_key].setVisible(is_visible)
            # Find button in layout
            button_widget = None
            item = self.path_edits[internal_key].parentWidget().layout().itemAtPosition(self.path_labels[internal_key].parentWidget().layout().getItemPosition(self.path_labels[internal_key])[0], 3)
            if item: button_widget = item.widget()
            if button_widget: button_widget.setVisible(is_visible)

            # Update label text (Required/Optional)
            # Find which YAML key corresponds to this internal key
            is_req = False
            is_opt = False
            for yaml_k, int_k in yaml_to_internal_map.items():
                if int_k == internal_key:
                    if yaml_k in required_inputs: is_req = True; break
                    if yaml_k in optional_inputs: is_opt = True; # Don't break, check required first
            base_text = label.text().split('(')[0].split(':')[0].strip() # Get base text
            if is_req: label.setText(f"{base_text}*:") # Add asterisk for required
            elif is_opt: label.setText(f"{base_text} (Optional):")
            else: label.setText(f"{base_text}:") # Should not happen if mapping is correct


        # --- Add Algorithm-Specific Parameters from YAML ---
        parameters = defn.get('parameters', {})
        row = 0
        for param_key, props in parameters.items():
            param_type = props.get('type', 'str').lower()
            label_text = props.get('description', param_key) + ":"
            default_val = props.get('default')
            min_val = props.get('min')
            max_val = props.get('max')
            step = props.get('step')
            decimals = props.get('decimals')
            choices = props.get('choices') # For combo box type

            widget_class = None
            if param_type == 'int': widget_class = QSpinBox
            elif param_type == 'float': widget_class = QDoubleSpinBox
            elif param_type == 'bool': widget_class = QCheckBox; label_text = label_text.replace(':','') # Checkbox has own label
            elif param_type == 'choice' and choices: widget_class = QComboBox
            elif param_type == 'str': widget_class = QLineEdit
            else:
                self.log_output.append(f"Warning: Unsupported parameter type '{param_type}' for '{param_key}'. Using QLineEdit.")
                widget_class = QLineEdit

            self.add_param_widget(param_key, label_text, widget_class, row,
                                  min_val, max_val, step, decimals, default_val, choices)
            row += 1

    def add_param_widget(self, key, label_text, widget_type, row, min_val=None, max_val=None, step=None, decimals=None, default=None, choices=None):
        label = QLabel(label_text); label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widget = widget_type()
        widget.setMinimumHeight(28) # Consistent height

        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            if min_val is not None: widget.setMinimum(min_val)
            if max_val is not None: widget.setMaximum(max_val)
            if step is not None: widget.setSingleStep(step)
            if isinstance(widget, QDoubleSpinBox) and decimals is not None: widget.setDecimals(decimals)
            if default is not None: widget.setValue(default)
        elif isinstance(widget, QCheckBox):
            label.setVisible(False) # Hide separate label for checkbox
            widget.setText(label_text) # Use label text for checkbox
            if default is not None: widget.setChecked(bool(default))
        elif isinstance(widget, QComboBox):
            if choices: widget.addItems(choices)
            if default is not None and default in choices: widget.setCurrentText(default)
        elif isinstance(widget, QLineEdit):
            if default is not None: widget.setText(str(default))

        if label.isVisible(): self.params_layout.addWidget(label, row, 0)
        self.params_layout.addWidget(widget, row, 1)
        self.current_model_params[key] = widget

    def get_parameters(self):
        params = {}
        for key, widget in self.current_model_params.items():
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)): params[key] = widget.value()
            elif isinstance(widget, QCheckBox): params[key] = widget.isChecked()
            elif isinstance(widget, QComboBox): params[key] = widget.currentText()
            elif isinstance(widget, QLineEdit): params[key] = widget.text()
        return params

    def get_paths_for_model(self, algo_key):
        # ... (Logic remains the same as previous version) ...
        paths = {}
        ui_paths = {key: edit.text().strip() for key, edit in self.path_edits.items()}
        # Define the mapping from UI key fragments to model argument names
        ui_to_model_map = {
            'Fine Ref 1': ['F_t0', 'F_t1', 'F_tb'],
            'Coarse Ref 1': ['C_t0', 'C_t1', 'C_tb'],
            'Fine Ref 2': ['F_t2'],
            'Coarse Ref 2': ['C_t2'],
            'Coarse Target': ['C_t1_pred', 'C_tp', 'C_t1'],
            'Mask Ref 1': ['mask_t0', 'mask_ref', 'mask_t1'],
            'Mask Target': ['mask_t1', 'mask_target', 'mask_tp'],
            'Mask Ref 2': ['mask_t2'],
            'Truth Target': ['target']
        }
        model_paths = {}
        for ui_key_base, model_keys in ui_to_model_map.items():
            full_ui_key = next((k for k, edit in self.path_edits.items() if ui_key_base in k and edit.isVisible() and edit.text().strip()), None)
            if full_ui_key:
                path = ui_paths[full_ui_key]
                for mk in model_keys:
                    model_paths[f"{mk}_path"] = path # Add _path suffix
        return model_paths


    def run_fusion(self):
        # ... (Logic remains the same as previous version, including the fix for 'output_path') ...
        if self.fusion_thread and self.fusion_thread.isRunning():
            QMessageBox.warning(self, "Busy", "Fusion process is already running.")
            return

        self.log_output.clear(); self.log_output.append("Starting fusion process...")
        self.progress_bar.setVisible(True); self.progress_bar.setRange(0, 0)
        self.run_button.setEnabled(False)

        try:
            algo_key = self.algo_combo.currentData() # Get key from user data
            params = self.get_parameters()
            paths = self.get_paths_for_model(algo_key)
            output_path = self.output_edit.text().strip()
            loader_type = "numpy" if "NumPy" in self.loader_combo.currentText() else "gdal"
            save_type = "numpy" if "NumPy" in self.saver_combo.currentText() else "gdal"
            validate = self.validate_check.isChecked()
            do_clip = self.clip_check.isChecked()
            clip_min = self.clip_min_widget.value() if do_clip else None
            clip_max = self.clip_max_widget.value() if do_clip else None

            if not output_path: raise ValueError("Output path cannot be empty.")

            # --- Instantiate Model ---
            model = create_model_instance(algo_key, 'cuda_v1', params, verbose=True) # Assume cuda_v1 for now
            model.clip_output = do_clip
            model.clip_min_val = clip_min if clip_min is not None else -np.inf
            model.clip_max_val = clip_max if clip_max is not None else np.inf

            # --- Prepare predict arguments ---
            predict_args = paths.copy()
            predict_args['output_path'] = output_path # Correct key
            predict_args['loader_type'] = loader_type
            predict_args['save_type'] = save_type
            predict_args['validate'] = validate
            predict_args_final = {k.replace('_path', ''): v for k, v in predict_args.items()}

            # --- Basic path validation ---
            defn = get_algorithm_definition(algo_key)
            required_yaml_keys = list(defn.get('inputs', {}).get('required', {}).keys())
            missing_predict_args = [req for req in required_yaml_keys if not predict_args_final.get(req)]
            if missing_predict_args:
                raise ValueError(f"Missing required input paths for {algo_key}: {', '.join(missing_predict_args)}")
            if validate and not predict_args_final.get('target'):
                self.log_output.append("Warning: Validation checked, but no Truth Target Path provided. Skipping validation.")
                predict_args_final['validate'] = False

            # --- Run in Thread ---
            self.fusion_thread = FusionThread(model, predict_args_final)
            self.fusion_thread.progress_signal.connect(self.update_progress)
            self.fusion_thread.result_signal.connect(self.on_fusion_complete)
            self.fusion_thread.finished_signal.connect(self.on_thread_finished)
            self.fusion_thread.start()

        except ValueError as ve:
            QMessageBox.warning(self, "Input Error", str(ve))
            self.log_output.append(f"Error: {ve}")
            self.progress_bar.setVisible(False); self.run_button.setEnabled(True)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An unexpected error occurred: {e}\n{traceback.format_exc()}")
            self.log_output.append(f"Unexpected Error: {e}\n{traceback.format_exc()}")
            self.progress_bar.setVisible(False); self.run_button.setEnabled(True)


    def update_progress(self, value, message):
        # ... (same as before) ...
        if message: self.log_output.append(message)
        if value >= 0:
            self.progress_bar.setRange(0, 100); self.progress_bar.setValue(value)
        else: self.progress_bar.setRange(0, 0) # Indeterminate


    def on_fusion_complete(self, result_or_exception):
        # ... (same as before) ...
        if isinstance(result_or_exception, Exception):
            error_message = f"Fusion failed: {result_or_exception}"
            self.log_output.append(error_message)
            QMessageBox.critical(self, "Fusion Error", f"Fusion process failed.\nSee log for details.\nError: {result_or_exception}")
        else:
            self.log_output.append("Fusion process completed successfully.")
            QMessageBox.information(self, "Success", "Fusion process completed successfully!")


    def on_thread_finished(self):
        # ... (same as before) ...
        self.progress_bar.setVisible(False)
        self.run_button.setEnabled(True)
        self.fusion_thread = None