from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                           QPushButton, QLabel, QStatusBar, QMessageBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont
import cv2
import numpy as np
import threading
import time

from src.models.facial_emotion import FacialEmotionRecognizer
from src.models.audio_emotion import AudioEmotionRecognizer
from src.models.text_emotion import TextEmotionAnalyzer
from src.models.fusion_model import EmotionFusionModel
from src.utils.logger import setup_logger, EmotionResult
from src.gui.widgets import (VideoDisplayWidget, EmotionDisplayWidget,
                             TextInputWidget, ControlPanelWidget)

logger = setup_logger("emotion_recognition")

class ProcessingThread(QThread):
    """Thread for processing video frames."""
    
    frame_processed = pyqtSignal(np.ndarray, str, float, dict)
    error_occurred = pyqtSignal(str)
    
    def __init__(self, facial_recognizer, audio_recognizer, text_analyzer, fusion_model):
        super().__init__()
        self.facial = facial_recognizer
        self.audio = audio_recognizer
        self.text = text_analyzer
        self.fusion = fusion_model
        self.running = False
        self.cap = None
    
    def run(self):
        """Run processing thread."""
        try:
            self.cap = cv2.VideoCapture(0)
            
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Facial emotion recognition
                facial_result = self.facial.predict(frame)
                
                # Emit signal with results
                emotion_probs = facial_result.probabilities
                self.frame_processed.emit(
                    frame,
                    facial_result.emotion,
                    facial_result.confidence,
                    emotion_probs
                )
                
                time.sleep(0.033)  # ~30 FPS
        
        except Exception as e:
            logger.error(f"Error in processing thread: {e}")
            self.error_occurred.emit(str(e))
        
        finally:
            if self.cap:
                self.cap.release()
    
    def stop(self):
        """Stop the processing thread."""
        self.running = False

class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Multimodal Emotion Recognition System")
        self.setGeometry(100, 100, 1400, 900)
        
        # Initialize models
        logger.info("Initializing emotion recognition models...")
        self.facial = FacialEmotionRecognizer()
        self.audio = AudioEmotionRecognizer()
        self.text = TextEmotionAnalyzer()
        self.fusion = EmotionFusionModel()
        
        logger.info("Models initialized successfully")
        
        # Initialize UI
        self.init_ui()
        
        # Video capture
        self.cap = None
        self.processing_thread = None
    
    def init_ui(self):
        """Initialize user interface."""
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout()
        
        # Left panel (video and emotions)
        left_layout = QVBoxLayout()
        
        # Video display
        self.video_widget = VideoDisplayWidget(640, 480)
        left_layout.addWidget(QLabel("Video Feed"))
        left_layout.addWidget(self.video_widget)
        
        # Emotion display
        self.emotion_widget = EmotionDisplayWidget()
        left_layout.addWidget(QLabel("Emotion Analysis"))
        left_layout.addWidget(self.emotion_widget)
        
        # Controls
        control_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self.on_start)
        self.start_btn.setFixedWidth(100)
        
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.on_stop)
        self.stop_btn.setFixedWidth(100)
        self.stop_btn.setEnabled(False)
        
        self.stats_btn = QPushButton("Statistics")
        self.stats_btn.clicked.connect(self.show_statistics)
        
        control_layout.addWidget(self.start_btn)
        control_layout.addWidget(self.stop_btn)
        control_layout.addWidget(self.stats_btn)
        control_layout.addStretch()
        
        left_layout.addLayout(control_layout)
        
        # Right panel (settings and text input)
        right_layout = QVBoxLayout()
        
        # Control panel
        self.control_panel = ControlPanelWidget()
        right_layout.addWidget(self.control_panel)
        
        # Text input widget
        self.text_widget = TextInputWidget()
        self.text_widget.text_submitted.connect(self.on_text_submitted)
        right_layout.addWidget(self.text_widget)
        
        # Combine panels
        main_layout.addLayout(left_layout, 2)
        main_layout.addLayout(right_layout, 1)
        
        central_widget.setLayout(main_layout)
        
        # Status bar
        self.statusBar().showMessage("Ready")
        
        # Apply dark theme
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            QPushButton {
                background-color: #0d47a1;
                color: white;
                border: none;
                padding: 5px;
                border-radius: 3px;
            }
            QPushButton:hover {
                background-color: #1565c0;
            }
            QPushButton:pressed {
                background-color: #0d47a1;
            }
            QLabel {
                color: #ffffff;
            }
            QTextEdit {
                background-color: #2d2d2d;
                color: #ffffff;
                border: 1px solid #555;
            }
            QSlider {
                color: #ffffff;
            }
        """)
    
    def on_start(self):
        """Handle start button click."""
        logger.info("Starting emotion recognition system")
        
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.statusBar().showMessage("Running...")
        
        # Start video processing thread
        self.processing_thread = ProcessingThread(
            self.facial, self.audio, self.text, self.fusion
        )
        self.processing_thread.running = True
        self.processing_thread.frame_processed.connect(self.on_frame_processed)
        self.processing_thread.error_occurred.connect(self.on_error)
        self.processing_thread.start()
    
    def on_stop(self):
        """Handle stop button click."""
        logger.info("Stopping emotion recognition system")
        
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.statusBar().showMessage("Stopped")
        
        if self.processing_thread:
            self.processing_thread.stop()
            self.processing_thread.wait()
            self.processing_thread = None
    
    def on_frame_processed(self, frame, emotion, confidence, probabilities):
        """Handle processed frame signal."""
        self.video_widget.update_frame(frame)
        self.emotion_widget.update_emotion(emotion, confidence, probabilities)
    
    def on_text_submitted(self, text):
        """Handle text submission."""
        logger.info(f"Analyzing text: {text}")
        
        text_result = self.text.predict(text)
        self.emotion_widget.update_emotion(
            text_result.emotion,
            text_result.confidence,
            text_result.probabilities
        )
        
        self.statusBar().showMessage(
            f"Text analyzed: {text_result.emotion} ({text_result.confidence*100:.1f}%)"
        )
    
    def on_error(self, error_msg):
        """Handle errors."""
        logger.error(f"Processing error: {error_msg}")
        QMessageBox.critical(self, "Error", f"An error occurred:\n{error_msg}")
        self.on_stop()
    
    def show_statistics(self):
        """Show statistics dialog."""
        stats = self.fusion.get_stats()
        
        if not stats:
            QMessageBox.information(self, "Statistics", "No data collected yet.")
            return
        
        msg = "Emotion Recognition Statistics\n\n"
        msg += f"Total Frames: {stats.get('total_frames', 0)}\n"
        msg += f"Most Common Emotion: {stats.get('most_common_emotion', 'N/A')}\n"
        msg += f"Average Confidence: {stats.get('avg_confidence', 0):.2%}\n"
        msg += f"Confidence Range: {stats.get('min_confidence', 0):.2%} - {stats.get('max_confidence', 0):.2%}\n"
        
        if 'emotion_distribution' in stats:
            msg += "\nEmotion Distribution:\n"
            for emotion, count in stats['emotion_distribution'].items():
                percentage = (count / stats['total_frames']) * 100
                msg += f"  {emotion}: {count} ({percentage:.1f}%)\n"
        
        QMessageBox.information(self, "Statistics", msg)
    
    def closeEvent(self, event):
        """Handle window close event."""
        self.on_stop()
        event.accept()
