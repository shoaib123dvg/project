import numpy as np
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except (ImportError, Exception):
    TENSORFLOW_AVAILABLE = False

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except (ImportError, Exception) as e:
    TRANSFORMERS_AVAILABLE = False
    print(f"Warning: Transformers not available ({str(e)}), using fallback")

from typing import Dict
from src.utils.logger import EmotionResult
from src.utils.data_processing import preprocess_text
import os

class TextEmotionAnalyzer:
    """
    Text-based emotion analysis using transformer models.
    
    Emotions: joy, sadness, anger, fear, surprise, disgust, neutral
    """
    
    EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]
    
    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-emotion"):
        """
        Initialize text emotion analyzer.
        
        Args:
            model_name: HuggingFace model name for emotion classification
        """
        self.model_name = model_name
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the transformer-based emotion classification model."""
        if not TRANSFORMERS_AVAILABLE:
            print("Transformers library not available, using fallback sentiment analyzer")
            return
        
        try:
            device = 0 if (TENSORFLOW_AVAILABLE and tf.config.list_physical_devices('GPU')) else -1
            self.model = pipeline(
                "text-classification",
                model=self.model_name,
                device=device
            )
            print(f"Loaded emotion classifier: {self.model_name}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Using fallback emotion classifier...")
            try:
                # Fallback to a lighter model
                self.model = pipeline(
                    "text-classification",
                    model="j-hartmann/emotion-english-distilroberta-base",
                    device=-1
                )
            except Exception as e2:
                print(f"Error loading fallback model: {e2}")
                self.model = None
    
    def predict(self, text: str) -> EmotionResult:
        """
        Predict emotion from text.
        
        Args:
            text: Input text
            
        Returns:
            EmotionResult with predicted emotion and probabilities
        """
        if not text or len(text.strip()) == 0:
            return EmotionResult("neutral", 0.0, {e: 0.0 for e in self.EMOTIONS})
        
        # Preprocess text
        text = preprocess_text(text)
        
        if not text or len(text.strip()) == 0:
            return EmotionResult("neutral", 0.0, {e: 0.0 for e in self.EMOTIONS})
        
        try:
            if self.model is None:
                return EmotionResult("neutral", 0.5, {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS})
            
            # Get predictions from model
            predictions = self.model(text)
            
            # Handle different output formats
            emotion_probs = {}
            primary_emotion = "neutral"
            primary_confidence = 0.0
            
            if isinstance(predictions, list) and len(predictions) > 0:
                for pred in predictions:
                    label = pred.get('label', 'neutral').lower()
                    score = float(pred.get('score', 0.0))
                    
                    # Map to unified emotion set
                    mapped_emotion = self._map_emotion(label)
                    emotion_probs[mapped_emotion] = score
                    
                    if score > primary_confidence:
                        primary_emotion = mapped_emotion
                        primary_confidence = score
            
            # Ensure all emotions have a probability
            for emotion in self.EMOTIONS:
                if emotion not in emotion_probs:
                    emotion_probs[emotion] = 0.0
            
            return EmotionResult(primary_emotion, primary_confidence, emotion_probs)
        
        except Exception as e:
            print(f"Error during prediction: {e}")
            return EmotionResult("neutral", 0.5, {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS})
    
    def predict_batch(self, texts: list) -> list:
        """
        Predict emotions for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of EmotionResult objects
        """
        return [self.predict(text) for text in texts]
    
    def _map_emotion(self, label: str) -> str:
        """
        Map model output emotion to unified emotion set.
        
        Args:
            label: Model output label
            
        Returns:
            Mapped emotion
        """
        label = label.lower().strip()
        
        mapping = {
            'joy': 'joy',
            'happy': 'joy',
            'happiness': 'joy',
            'sadness': 'sadness',
            'sad': 'sadness',
            'anger': 'anger',
            'angry': 'anger',
            'fear': 'fear',
            'surprise': 'surprise',
            'disgust': 'disgust',
            'neutral': 'neutral',
            'none': 'neutral',
        }
        
        return mapping.get(label, 'neutral')

class SentimentAnalyzer:
    """Additional sentiment analysis for text input."""
    
    def __init__(self):
        """Initialize sentiment analyzer."""
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize sentiment analysis model."""
        try:
            self.model = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
                device=-1
            )
        except Exception as e:
            print(f"Error loading sentiment model: {e}")
            self.model = None
    
    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with POSITIVE and NEGATIVE scores
        """
        if not text or self.model is None:
            return {"POSITIVE": 0.5, "NEGATIVE": 0.5}
        
        try:
            result = self.model(text)[0]
            label = result.get('label', 'NEUTRAL').upper()
            score = float(result.get('score', 0.5))
            
            if label == 'POSITIVE':
                return {"POSITIVE": score, "NEGATIVE": 1.0 - score}
            else:
                return {"POSITIVE": 1.0 - score, "NEGATIVE": score}
        
        except Exception as e:
            print(f"Error during sentiment analysis: {e}")
            return {"POSITIVE": 0.5, "NEGATIVE": 0.5}
