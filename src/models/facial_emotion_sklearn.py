"""
Facial emotion recognition using scikit-learn (CPU-compatible).
Works on ANY CPU without AVX2/SSE support.
"""

import numpy as np
import cv2
import os
import joblib
from pathlib import Path
from typing import Tuple, Dict, List
from src.utils.logger import EmotionResult

class FacialEmotionRecognizer:
    """Facial emotion recognition using sklearn MLP classifier."""
    
    EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprised"]
    MODEL_SIZE = (48, 48)
    
    def __init__(self, use_pretrained: bool = True, model_path: str = None):
        """Initialize facial emotion recognizer."""
        self.use_pretrained = use_pretrained
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self._initialize_model()
    
    def _initialize_model(self):
        """Load pre-trained sklearn model."""
        # Try to load sklearn model
        sklearn_model_path = Path(__file__).parent.parent.parent / "data/trained_models/facial_emotion_sklearn.pkl"
        sklearn_scaler_path = Path(__file__).parent.parent.parent / "data/trained_models/facial_scaler.pkl"
        
        try:
            if sklearn_model_path.exists() and sklearn_scaler_path.exists():
                self.model = joblib.load(sklearn_model_path)
                self.scaler = joblib.load(sklearn_scaler_path)
                print("✅ Loaded pre-trained facial emotion model (sklearn)")
                return
        except Exception as e:
            print(f"⚠️  Could not load sklearn model: {e}")
        
        # Fallback: use feature-based prediction
        print("⚠️  Using feature-based facial emotion analysis")
    
    def _extract_facial_features(self, face_roi: np.ndarray) -> np.ndarray:
        """Extract facial features for emotion detection."""
        try:
            rows, cols = face_roi.shape
            
            # Eye detection
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            eyes = eye_cascade.detectMultiScale(face_roi, 1.1, 4)
            eye_confidence = min(len(eyes) / 2.0, 1.0)
            
            # Mouth analysis
            lower_face = face_roi[rows//2:, :]
            mouth_intensity = np.mean(lower_face)
            
            # Edge detection
            edges = cv2.Canny(face_roi, 100, 200)
            edge_density = np.sum(edges) / edges.size
            
            return np.array([eye_confidence, mouth_intensity, edge_density])
        except:
            return np.array([0.33, 0.5, 0.3])
    
    def _predict_emotion_from_features(self, features: np.ndarray) -> dict:
        """Predict emotion based on facial features."""
        eye_confidence, mouth_intensity, edge_density = features
        
        emotion_scores = {
            "Happy": max(0, (mouth_intensity - 100) / 50 + 0.3),
            "Sad": max(0, (120 - mouth_intensity) / 40 + 0.2),
            "Angry": max(0, edge_density + 0.2),
            "Surprised": max(0, eye_confidence + 0.2),
            "Neutral": 0.4,
            "Disgust": max(0, (edge_density - 0.2) * 0.5 + 0.1),
            "Fear": max(0, eye_confidence + edge_density - 0.2)
        }
        
        total = sum(emotion_scores.values())
        if total > 0:
            emotion_scores = {e: max(0.05, v / total) for e, v in emotion_scores.items()}
        
        return emotion_scores
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces in image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces
    
    def predict(self, image: np.ndarray) -> EmotionResult:
        """Predict emotion from image."""
        faces = self.detect_faces(image)
        
        if len(faces) == 0:
            return EmotionResult("No Face", 0.0, {e: 0.0 for e in self.EMOTIONS})
        
        face = faces[0]
        x, y, w, h = face
        face_roi = image[y:y+h, x:x+w]
        
        # Preprocess
        face_roi_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        face_roi_resized = cv2.resize(face_roi_gray, self.MODEL_SIZE)
        
        # Extract features
        features = self._extract_facial_features(face_roi_resized)
        
        # Try to use sklearn model
        try:
            if self.model is not None and self.scaler is not None:
                face_roi_flat = face_roi_resized.astype(np.float32).flatten() / 255.0
                face_roi_scaled = self.scaler.transform([face_roi_flat])
                proba = self.model.predict_proba(face_roi_scaled)[0]
            else:
                # Fall back to feature-based
                emotion_scores = self._predict_emotion_from_features(features)
                proba = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        except Exception as e:
            print(f"Prediction error: {e}")
            emotion_scores = self._predict_emotion_from_features(features)
            proba = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        
        # Normalize
        proba = np.maximum(proba, 0.05)
        proba = proba / proba.sum()
        
        emotion_probs = {emotion: float(prob) for emotion, prob in zip(self.EMOTIONS, proba)}
        emotion = self.EMOTIONS[np.argmax(proba)]
        confidence = float(np.max(proba))
        
        return EmotionResult(emotion, confidence, emotion_probs)
    
    def predict_batch(self, images: list) -> list:
        """Predict emotions for multiple images."""
        return [self.predict(img) for img in images]
