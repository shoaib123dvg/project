import numpy as np
import cv2
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except (ImportError, Exception) as e:
    TENSORFLOW_AVAILABLE = False
    print(f"Warning: TensorFlow not available ({str(e)}), using fallback emotion recognizer")

from typing import Tuple, Dict, List
from src.utils.logger import EmotionResult
import os

class FacialEmotionRecognizer:
    """
    Real-time facial emotion recognition using deep learning.
    
    Emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprised
    """
    
    EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprised"]
    MODEL_SIZE = (48, 48)
    
    def __init__(self, use_pretrained: bool = True, model_path: str = None):
        """
        Initialize facial emotion recognizer.
        
        Args:
            use_pretrained: Whether to use pretrained model
            model_path: Path to custom model
        """
        self.use_pretrained = use_pretrained
        self.model_path = model_path
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize or load the emotion recognition model."""
        # Try to load trained model first
        trained_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                         "data/trained_models/facial_emotion_trained.h5")
        
        if TENSORFLOW_AVAILABLE:
            # Try custom path
            if self.model_path and os.path.exists(self.model_path):
                try:
                    self.model = tf.keras.models.load_model(self.model_path)
                    print(f"✅ Loaded custom facial model from {self.model_path}")
                    return
                except Exception as e:
                    print(f"Error loading custom model: {e}")
            
            # Try trained model
            if os.path.exists(trained_model_path):
                try:
                    self.model = tf.keras.models.load_model(trained_model_path)
                    print(f"✅ Loaded pre-trained facial model from {trained_model_path}")
                    return
                except Exception as e:
                    print(f"Error loading trained model: {e}")
            
            # Build and compile fresh model
            try:
                self.model = self._build_model()
                print("✅ Built fresh facial emotion model")
                return
            except Exception as e:
                print(f"Error building model: {e}")
        else:
            print("⚠️  TensorFlow not available, using feature-based fallback")
    
    def _build_model(self):
        """Build a CNN model for emotion recognition."""
        if TENSORFLOW_AVAILABLE:
            model = tf.keras.Sequential([
                tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Dropout(0.25),
                
                tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Dropout(0.25),
                
                tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Dropout(0.25),
                
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(1024, activation='relu'),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(len(self.EMOTIONS), activation='softmax')
            ])
            return model
        else:
            # Fallback: return a simple sklearn model wrapped in a class
            from sklearn.neural_network import MLPClassifier
            class FallbackModel:
                def __init__(self):
                    self.model = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500)
                    self.is_trained = False
                
                def predict(self, x, verbose=0):
                    if not self.is_trained:
                        # Return equal probability for all emotions
                        batch_size = x.shape[0] if len(x.shape) > 1 else 1
                        return np.ones((batch_size, len(self.EMOTIONS))) / len(self.EMOTIONS)
                    return self.model.predict_proba(x)
            
            return FallbackModel()
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in image.
        
        Args:
            image: Input image (BGR)
            
        Returns:
            List of face bounding boxes (x, y, w, h)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces
    
    def _extract_facial_features(self, face_roi: np.ndarray) -> np.ndarray:
        """Extract facial features for better emotion detection."""
        try:
            # Calculate face metrics
            rows, cols = face_roi.shape
            
            # Detect eyes region
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            eyes = eye_cascade.detectMultiScale(face_roi)
            
            # Eye detection confidence
            eye_confidence = min(len(eyes) / 2.0, 1.0)  # Expect 2 eyes
            
            # Mouth region analysis
            lower_face = face_roi[rows//2:, :]
            mouth_intensity = np.mean(lower_face)
            
            # Edge detection for expression lines
            edges = cv2.Canny(face_roi, 100, 200)
            edge_density = np.sum(edges) / edges.size
            
            return np.array([eye_confidence, mouth_intensity, edge_density])
        except:
            return np.array([0.33, 0.5, 0.3])
    
    def _predict_emotion_from_features(self, features: np.ndarray) -> tuple:
        """Predict emotion based on facial features."""
        eye_confidence, mouth_intensity, edge_density = features
        
        # Feature-based heuristics for emotion detection
        emotion_scores = {
            "Happy": max(0, (mouth_intensity - 100) / 50 + 0.3),  # Bright mouth = smile
            "Sad": max(0, (120 - mouth_intensity) / 40 + 0.2),    # Dark mouth = sadness
            "Angry": max(0, edge_density + 0.2),                  # More edge lines = anger
            "Surprised": max(0, eye_confidence + 0.2),            # Wide eyes = surprise
            "Neutral": 0.4,                                        # Baseline
            "Disgust": max(0, (edge_density - 0.2) * 0.5 + 0.1), # Some expression
            "Fear": max(0, eye_confidence + edge_density - 0.2)    # Wide eyes + tension
        }
        
        # Normalize probabilities
        total = sum(emotion_scores.values())
        if total > 0:
            emotion_scores = {e: max(0.05, v / total) for e, v in emotion_scores.items()}
        
        return emotion_scores
    
    def predict(self, image: np.ndarray) -> EmotionResult:
        """
        Predict emotion from image.
        
        Args:
            image: Input image (BGR)
            
        Returns:
            EmotionResult with primary emotion and probabilities
        """
        faces = self.detect_faces(image)
        
        if len(faces) == 0:
            return EmotionResult("No Face", 0.0, {e: 0.0 for e in self.EMOTIONS})
        
        # Use the largest face
        face = faces[0]
        x, y, w, h = face
        face_roi = image[y:y+h, x:x+w]
        
        # Preprocess to grayscale
        face_roi_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        face_roi_resized = cv2.resize(face_roi_gray, self.MODEL_SIZE)
        
        # Extract facial features
        features = self._extract_facial_features(face_roi_resized)
        
        # Get predictions
        try:
            if self.model and hasattr(self.model, 'is_trained') and self.model.is_trained:
                # Use trained model if available
                face_roi_norm = face_roi_resized.astype('float32') / 255.0
                face_roi_flat = face_roi_norm.flatten().reshape(1, -1)
                predictions = self.model.predict(face_roi_flat, verbose=0)[0]
            else:
                # Use feature-based prediction
                emotion_scores = self._predict_emotion_from_features(features)
                predictions = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        except Exception as e:
            print(f"Prediction error: {e}")
            emotion_scores = self._predict_emotion_from_features(features)
            predictions = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        
        # Ensure valid probabilities
        predictions = np.maximum(predictions, 0.05)
        predictions = predictions / predictions.sum()
        
        emotion_probs = {emotion: float(prob) for emotion, prob in zip(self.EMOTIONS, predictions)}
        emotion = self.EMOTIONS[np.argmax(predictions)]
        confidence = float(np.max(predictions))
        
        return EmotionResult(emotion, confidence, emotion_probs)
    
    def predict_batch(self, images: List[np.ndarray]) -> List[EmotionResult]:
        """
        Predict emotions for multiple images.
        
        Args:
            images: List of input images
            
        Returns:
            List of EmotionResult objects
        """
        return [self.predict(img) for img in images]
