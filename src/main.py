"""
Main entry point for the Multimodal Emotion Recognition System.
"""

import sys
import os
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QIcon

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.gui.main_window import MainWindow
from src.utils.logger import setup_logger

def main():
    """Main application entry point."""
    # Setup logger
    logger = setup_logger("emotion_recognition_app")
    logger.info("Starting Multimodal Emotion Recognition System")
    
    # Create Qt application
    app = QApplication(sys.argv)
    
    # Create main window
    window = MainWindow()
    window.show()
    
    # Run application
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
