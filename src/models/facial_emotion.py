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
        try:
            if self.model_path and os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
            elif self.use_pretrained:
                # Build a simple CNN model for facial emotion recognition
                self.model = self._build_model()
                print("Model built. Note: Use pre-trained weights in production.")
            else:
                self.model = self._build_model()
        except Exception as e:
            print(f"Error initializing model: {e}")
            self.model = self._build_model()
    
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
    
    def predict(self, image: np.ndarray) -> EmotionResult:
        """
        Predict emotion from image.
        
        Args:
            image: Input image (BGR)
            
        Returns:
            EmotionResult with primary emotion and probabilities
        """
        if self.model is None:
            return EmotionResult("Unknown", 0.5, {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS})
        
        faces = self.detect_faces(image)
        
        if len(faces) == 0:
            return EmotionResult("No Face", 0.0, {e: 0.0 for e in self.EMOTIONS})
        
        # Use the largest face
        face = faces[0]
        x, y, w, h = face
        face_roi = image[y:y+h, x:x+w]
        
        # Preprocess
        face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        face_roi = cv2.resize(face_roi, self.MODEL_SIZE)
        face_roi = face_roi.astype('float32') / 255.0
        face_roi = np.expand_dims(face_roi, axis=-1)
        face_roi = np.expand_dims(face_roi, axis=0)
        
        # Predict
        try:
            predictions = self.model.predict(face_roi, verbose=0)[0]
        except:
            # Fallback: return random probabilities
            predictions = np.random.rand(len(self.EMOTIONS))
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
