from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                           QPushButton, QTextEdit, QSlider, QComboBox)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QPixmap, QImage, QFont
import numpy as np
import cv2

class VideoDisplayWidget(QWidget):
    """Widget for displaying video frames."""
    
    def __init__(self, width: int = 640, height: int = 480):
        super().__init__()
        self.width = width
        self.height = height
        self.init_ui()
    
    def init_ui(self):
        """Initialize UI components."""
        layout = QVBoxLayout()
        
        self.image_label = QLabel()
        self.image_label.setFixedSize(self.width, self.height)
        self.image_label.setStyleSheet("border: 2px solid #333; background-color: #000;")
        
        layout.addWidget(self.image_label)
        self.setLayout(layout)
    
    def update_frame(self, frame: np.ndarray):
        """
        Update display with new frame.
        
        Args:
            frame: OpenCV image (BGR)
        """
        if frame is None:
            return
        
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize if needed
        h, w = frame.shape[:2]
        if h != self.height or w != self.width:
            frame = cv2.resize(frame, (self.width, self.height))
        
        # Convert to QImage
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Update label
        pixmap = QPixmap.fromImage(qt_image)
        self.image_label.setPixmap(pixmap)

class EmotionDisplayWidget(QWidget):
    """Widget for displaying emotion detection results."""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        """Initialize UI components."""
        layout = QVBoxLayout()
        
        # Emotion label
        self.emotion_label = QLabel("Emotion: --")
        font = QFont()
        font.setPointSize(24)
        font.setBold(True)
        self.emotion_label.setFont(font)
        self.emotion_label.setStyleSheet("color: #00FF00;")
        
        # Confidence label
        self.confidence_label = QLabel("Confidence: 0%")
        conf_font = QFont()
        conf_font.setPointSize(14)
        self.confidence_label.setFont(conf_font)
        self.confidence_label.setStyleSheet("color: #00AA00;")
        
        # Probability bars
        self.prob_labels = {}
        prob_layout = QVBoxLayout()
        
        emotions = ["Happy", "Sad", "Angry", "Neutral", "Surprised", "Fear", "Disgust"]
        for emotion in emotions:
            h_layout = QHBoxLayout()
            
            label = QLabel(emotion)
            label.setFixedWidth(100)
            
            prob_label = QLabel("0%")
            prob_label.setFixedWidth(50)
            
            self.prob_labels[emotion] = prob_label
            
            h_layout.addWidget(label)
            h_layout.addWidget(prob_label)
            prob_layout.addLayout(h_layout)
        
        layout.addWidget(self.emotion_label)
        layout.addWidget(self.confidence_label)
        layout.addSpacing(10)
        layout.addLayout(prob_layout)
        layout.addStretch()
        
        self.setLayout(layout)
    
    def update_emotion(self, emotion: str, confidence: float, probabilities: dict):
        """
        Update emotion display.
        
        Args:
            emotion: Detected emotion
            confidence: Confidence score (0-1)
            probabilities: Dictionary of emotion probabilities
        """
        self.emotion_label.setText(f"Emotion: {emotion}")
        self.confidence_label.setText(f"Confidence: {confidence*100:.1f}%")
        
        for emotion_name, prob_label in self.prob_labels.items():
            if emotion_name in probabilities:
                prob = probabilities[emotion_name]
                prob_label.setText(f"{prob*100:.1f}%")

class TextInputWidget(QWidget):
    """Widget for text emotion analysis input."""
    
    text_submitted = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        """Initialize UI components."""
        layout = QVBoxLayout()
        
        title = QLabel("Text Emotion Analysis")
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        title.setFont(font)
        
        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText("Enter text here for emotion analysis...")
        self.text_edit.setMinimumHeight(100)
        
        button_layout = QHBoxLayout()
        
        submit_btn = QPushButton("Analyze")
        submit_btn.clicked.connect(self.on_submit)
        
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.text_edit.clear)
        
        button_layout.addWidget(submit_btn)
        button_layout.addWidget(clear_btn)
        
        layout.addWidget(title)
        layout.addWidget(self.text_edit)
        layout.addLayout(button_layout)
        
        self.setLayout(layout)
    
    def on_submit(self):
        """Handle submit button click."""
        text = self.text_edit.toPlainText()
        if text.strip():
            self.text_submitted.emit(text)
    
    def get_text(self) -> str:
        """Get current text."""
        return self.text_edit.toPlainText()

class ControlPanelWidget(QWidget):
    """Widget for control settings."""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        """Initialize UI components."""
        layout = QVBoxLayout()
        
        title = QLabel("Settings")
        font = QFont()
        font.setPointSize(12)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        
        # Facial emotion weight
        facial_layout = QHBoxLayout()
        facial_layout.addWidget(QLabel("Facial Weight:"))
        self.facial_slider = QSlider(Qt.Horizontal)
        self.facial_slider.setMinimum(0)
        self.facial_slider.setMaximum(100)
        self.facial_slider.setValue(40)
        self.facial_value = QLabel("40%")
        self.facial_slider.valueChanged.connect(
            lambda v: self.facial_value.setText(f"{v}%")
        )
        facial_layout.addWidget(self.facial_slider)
        facial_layout.addWidget(self.facial_value)
        layout.addLayout(facial_layout)
        
        # Audio emotion weight
        audio_layout = QHBoxLayout()
        audio_layout.addWidget(QLabel("Audio Weight:"))
        self.audio_slider = QSlider(Qt.Horizontal)
        self.audio_slider.setMinimum(0)
        self.audio_slider.setMaximum(100)
        self.audio_slider.setValue(35)
        self.audio_value = QLabel("35%")
        self.audio_slider.valueChanged.connect(
            lambda v: self.audio_value.setText(f"{v}%")
        )
        audio_layout.addWidget(self.audio_slider)
        audio_layout.addWidget(self.audio_value)
        layout.addLayout(audio_layout)
        
        # Text emotion weight
        text_layout = QHBoxLayout()
        text_layout.addWidget(QLabel("Text Weight:"))
        self.text_slider = QSlider(Qt.Horizontal)
        self.text_slider.setMinimum(0)
        self.text_slider.setMaximum(100)
        self.text_slider.setValue(25)
        self.text_value = QLabel("25%")
        self.text_slider.valueChanged.connect(
            lambda v: self.text_value.setText(f"{v}%")
        )
        text_layout.addWidget(self.text_slider)
        text_layout.addWidget(self.text_value)
        layout.addLayout(text_layout)
        
        layout.addSpacing(10)
        
        # Modality toggles
        self.facial_checkbox = QPushButton("Facial: ON")
        self.facial_checkbox.setCheckable(True)
        self.facial_checkbox.setChecked(True)
        self.facial_checkbox.clicked.connect(
            lambda: self.facial_checkbox.setText(
                "Facial: ON" if self.facial_checkbox.isChecked() else "Facial: OFF"
            )
        )
        
        self.audio_checkbox = QPushButton("Audio: ON")
        self.audio_checkbox.setCheckable(True)
        self.audio_checkbox.setChecked(True)
        self.audio_checkbox.clicked.connect(
            lambda: self.audio_checkbox.setText(
                "Audio: ON" if self.audio_checkbox.isChecked() else "Audio: OFF"
            )
        )
        
        self.text_checkbox = QPushButton("Text: ON")
        self.text_checkbox.setCheckable(True)
        self.text_checkbox.setChecked(True)
        self.text_checkbox.clicked.connect(
            lambda: self.text_checkbox.setText(
                "Text: ON" if self.text_checkbox.isChecked() else "Text: OFF"
            )
        )
        
        layout.addWidget(self.facial_checkbox)
        layout.addWidget(self.audio_checkbox)
        layout.addWidget(self.text_checkbox)
        layout.addStretch()
        
        self.setLayout(layout)
    
    def get_weights(self) -> dict:
        """Get current fusion weights."""
        total = self.facial_slider.value() + self.audio_slider.value() + self.text_slider.value()
        if total == 0:
            total = 1
        
        return {
            'facial': self.facial_slider.value() / total,
            'audio': self.audio_slider.value() / total,
            'text': self.text_slider.value() / total,
        }
    
    def get_enabled_modalities(self) -> dict:
        """Get which modalities are enabled."""
        return {
            'facial': self.facial_checkbox.isChecked(),
            'audio': self.audio_checkbox.isChecked(),
            'text': self.text_checkbox.isChecked(),
        }
