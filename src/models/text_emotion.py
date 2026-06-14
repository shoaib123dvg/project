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

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except:
    TEXTBLOB_AVAILABLE = False

try:
    from nltk.sentiment import SentimentIntensityAnalyzer
    import nltk
    nltk.download('vader_lexicon', quiet=True)
    VADER_AVAILABLE = True
except:
    VADER_AVAILABLE = False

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
    
    def _predict_sentiment_based(self, text: str) -> EmotionResult:
        """Predict emotion using sentiment analysis (fallback when transformers unavailable)."""
        emotion_probs = {}
        
        # Try VADER sentiment analysis first
        if VADER_AVAILABLE:
            try:
                sia = SentimentIntensityAnalyzer()
                sentiment_scores = sia.polarity_scores(text)
                compound = sentiment_scores['compound']  # Range: -1 to 1
                
                # Map sentiment to emotions
                if compound > 0.5:
                    emotion_probs = {
                        "joy": 0.5,
                        "surprise": 0.2,
                        "sadness": 0.05,
                        "anger": 0.05,
                        "fear": 0.05,
                        "disgust": 0.05,
                        "neutral": 0.05
                    }
                elif compound > 0.1:
                    emotion_probs = {
                        "joy": 0.3,
                        "surprise": 0.15,
                        "sadness": 0.1,
                        "anger": 0.1,
                        "fear": 0.1,
                        "disgust": 0.1,
                        "neutral": 0.15
                    }
                elif compound < -0.5:
                    emotion_probs = {
                        "sadness": 0.35,
                        "anger": 0.3,
                        "disgust": 0.15,
                        "fear": 0.1,
                        "joy": 0.05,
                        "surprise": 0.03,
                        "neutral": 0.02
                    }
                elif compound < -0.1:
                    emotion_probs = {
                        "sadness": 0.25,
                        "anger": 0.2,
                        "disgust": 0.15,
                        "fear": 0.1,
                        "neutral": 0.2,
                        "joy": 0.05,
                        "surprise": 0.05
                    }
                else:
                    emotion_probs = {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS}
                
                primary_emotion = max(emotion_probs, key=emotion_probs.get)
                confidence = emotion_probs[primary_emotion]
                return EmotionResult(primary_emotion, confidence, emotion_probs)
            except Exception as e:
                print(f"VADER analysis error: {e}")
        
        # Try TextBlob as backup
        if TEXTBLOB_AVAILABLE:
            try:
                blob = TextBlob(text)
                polarity = blob.sentiment.polarity  # Range: -1 to 1
                
                if polarity > 0.5:
                    primary_emotion = "joy"
                    emotion_probs = {"joy": 0.5, "neutral": 0.2, "surprise": 0.15, "sadness": 0.05, "anger": 0.05, "fear": 0.03, "disgust": 0.02}
                elif polarity > 0.1:
                    primary_emotion = "neutral"
                    emotion_probs = {"neutral": 0.4, "joy": 0.3, "surprise": 0.15, "sadness": 0.08, "anger": 0.05, "fear": 0.01, "disgust": 0.01}
                elif polarity < -0.5:
                    primary_emotion = "sadness"
                    emotion_probs = {"sadness": 0.4, "anger": 0.3, "disgust": 0.15, "fear": 0.08, "neutral": 0.05, "joy": 0.01, "surprise": 0.01}
                else:
                    primary_emotion = "neutral"
                    emotion_probs = {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS}
                
                confidence = emotion_probs[primary_emotion]
                return EmotionResult(primary_emotion, confidence, emotion_probs)
            except Exception as e:
                print(f"TextBlob analysis error: {e}")
        
        # Fallback to keyword-based analysis
        text_lower = text.lower()
        
        # Define emotion keywords
        emotion_keywords = {
            "joy": ["happy", "joy", "love", "excellent", "wonderful", "great", "amazing", "awesome", "fantastic", "brilliant"],
            "sadness": ["sad", "unhappy", "depressed", "miserable", "sorry", "grief", "lonely", "hurt", "down", "blue"],
            "anger": ["angry", "furious", "rage", "hate", "mad", "irritated", "annoyed", "upset", "livid", "outraged"],
            "fear": ["fear", "afraid", "scared", "terrified", "anxious", "nervous", "worried", "panic", "dread"],
            "disgust": ["disgusting", "yuck", "gross", "horrible", "awful", "vile", "sick", "despise", "repulsive"],
            "surprise": ["surprised", "amazing", "wow", "astonished", "shocked", "stunned", "unexpected", "incredible"],
            "neutral": ["okay", "fine", "normal", "regular", "usual", "average", "standard"]
        }
        
        emotion_scores = {e: 0 for e in self.EMOTIONS}
        for emotion, keywords in emotion_keywords.items():
            for keyword in keywords:
                emotion_scores[emotion] += text_lower.count(keyword)
        
        total_matches = sum(emotion_scores.values())
        if total_matches > 0:
            emotion_probs = {e: max(0.05, v / total_matches) for e, v in emotion_scores.items()}
        else:
            emotion_probs = {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS}
        
        primary_emotion = max(emotion_probs, key=emotion_probs.get)
        confidence = emotion_probs[primary_emotion]
        return EmotionResult(primary_emotion, confidence, emotion_probs)
    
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
            # Try transformer model first
            if self.model is not None and TRANSFORMERS_AVAILABLE:
                predictions = self.model(text)
                
                emotion_probs = {}
                primary_emotion = "neutral"
                primary_confidence = 0.0
                
                if isinstance(predictions, list) and len(predictions) > 0:
                    for pred in predictions:
                        label = pred.get('label', 'neutral').lower()
                        score = float(pred.get('score', 0.0))
                        
                        mapped_emotion = self._map_emotion(label)
                        emotion_probs[mapped_emotion] = score
                        
                        if score > primary_confidence:
                            primary_emotion = mapped_emotion
                            primary_confidence = score
                
                for emotion in self.EMOTIONS:
                    if emotion not in emotion_probs:
                        emotion_probs[emotion] = 0.0
                
                return EmotionResult(primary_emotion, primary_confidence, emotion_probs)
            else:
                # Use sentiment-based fallback
                return self._predict_sentiment_based(text)
        
        except Exception as e:
            print(f"Error during prediction: {e}, using sentiment fallback")
            return self._predict_sentiment_based(text)
    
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
