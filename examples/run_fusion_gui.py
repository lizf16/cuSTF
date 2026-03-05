# examples/run_fusion_gui.py
import sys
from PyQt6.QtWidgets import QApplication
# Add project root to Python path if necessary
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import the dynamic GUI window
from cuSTFold.gui.main_window import FusionApp

def main():
    app = QApplication(sys.argv)
    # Optional: Apply a style (e.g., 'Fusion', 'Windows', 'macOS')
    # app.setStyle('Fusion')
    window = FusionApp()
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()