import numpy as np
import librosa
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except (ImportError, Exception) as e:
    TENSORFLOW_AVAILABLE = False
    print(f"Warning: TensorFlow not available ({str(e)}), using fallback")

from typing import Dict, Tuple
from src.utils.logger import EmotionResult
from src.utils.data_processing import extract_audio_features
import os

class AudioEmotionRecognizer:
    """
    Real-time audio emotion recognition using acoustic features and deep learning.
    
    Emotions: Happy, Sad, Angry, Neutral, Calm, Surprised, Disgust, Fear
    """
    
    EMOTIONS = ["Happy", "Sad", "Angry", "Neutral", "Calm", "Surprised", "Disgust", "Fear"]
    SAMPLE_RATE = 16000
    
    def __init__(self, use_pretrained: bool = True, model_path: str = None):
        """
        Initialize audio emotion recognizer.
        
        Args:
            use_pretrained: Whether to use pretrained model
            model_path: Path to custom model
        """
        self.use_pretrained = use_pretrained
        self.model_path = model_path
        self.model = None
        self.sample_rate = self.SAMPLE_RATE
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize or load the emotion recognition model."""
        try:
            if TENSORFLOW_AVAILABLE and self.model_path and os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
            else:
                self.model = self._build_model()
        except Exception as e:
            print(f"Error initializing model: {e}")
            self.model = self._build_model()
    
    def _build_model(self):
        """Build a neural network for emotion recognition from audio."""
        if TENSORFLOW_AVAILABLE:
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(199,)),  # MFCC + other features
                
                tf.keras.layers.Dense(256, activation='relu'),
                tf.keras.layers.Dropout(0.3),
                
                tf.keras.layers.Dense(128, activation='relu'),
                tf.keras.layers.Dropout(0.3),
                
                tf.keras.layers.Dense(64, activation='relu'),
                tf.keras.layers.Dropout(0.2),
                
                tf.keras.layers.Dense(len(self.EMOTIONS), activation='softmax')
            ])
            return model
        else:
            # Fallback: use sklearn
            from sklearn.neural_network import MLPClassifier
            class FallbackModel:
                def __init__(self):
                    self.model = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500)
                    self.is_trained = False
                
                def predict(self, x, verbose=0):
                    if not self.is_trained:
                        batch_size = x.shape[0] if len(x.shape) > 1 else 1
                        return np.ones((batch_size, len(self.EMOTIONS))) / len(self.EMOTIONS)
                    return self.model.predict_proba(x)
            
            return FallbackModel()
    
    def extract_features(self, audio_data: np.ndarray, sr: int = None) -> np.ndarray:
        """
        Extract features from audio data.
        
        Args:
            audio_data: Audio time series (mono)
            sr: Sample rate (uses self.sample_rate if None)
            
        Returns:
            Feature vector
        """
        if sr is None:
            sr = self.sample_rate
        
        # Resample if necessary
        if sr != self.sample_rate:
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate
        
        features = []
        
        # MFCC features (13 coefficients, with mean and std)
        mfcc = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
        features.extend(mfcc.mean(axis=1))
        features.extend(mfcc.std(axis=1))
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio_data)
        features.append(zcr.mean())
        features.append(zcr.std())
        
        # Spectral centroid
        spec_cent = librosa.feature.spectral_centroid(y=audio_data, sr=sr)
        features.append(spec_cent.mean())
        features.append(spec_cent.std())
        
        # Spectral rolloff
        spec_roll = librosa.feature.spectral_rolloff(y=audio_data, sr=sr)
        features.append(spec_roll.mean())
        features.append(spec_roll.std())
        
        # RMS Energy
        rms = librosa.feature.rms(y=audio_data)
        features.append(rms.mean())
        features.append(rms.std())
        
        # Chroma STFT (12 coefficients, with mean and std)
        chroma = librosa.feature.chroma_stft(y=audio_data, sr=sr)
        features.extend(chroma.mean(axis=1))
        features.extend(chroma.std(axis=1))
        
        # Chroma CQT (12 coefficients, with mean and std)
        chroma_cqt = librosa.feature.chroma_cqt(y=audio_data, sr=sr)
        features.extend(chroma_cqt.mean(axis=1))
        features.extend(chroma_cqt.std(axis=1))
        
        # Tempogram
        tempo, beats = librosa.beat.beat_track(y=audio_data, sr=sr)
        features.append(tempo)
        
        # Spectral contrast
        spec_contrast = librosa.feature.spectral_contrast(y=audio_data, sr=sr)
        features.extend(spec_contrast.mean(axis=1))
        features.extend(spec_contrast.std(axis=1))
        
        # Tonnetz (tonal centroid features)
        tonnetz = librosa.feature.tonnetz(y=audio_data, sr=sr)
        features.extend(tonnetz.mean(axis=1))
        features.extend(tonnetz.std(axis=1))
        
        # Poly features
        poly_feat = librosa.feature.poly_features(y=audio_data, sr=sr)
        features.extend(poly_feat.mean(axis=1))
        features.extend(poly_feat.std(axis=1))
        
        # Tempogram
        onset_env = librosa.onset.onset_strength(y=audio_data, sr=sr)
        features.append(onset_env.mean())
        features.append(onset_env.std())
        
        return np.array(features, dtype='float32')
    
    def predict(self, audio_data: np.ndarray, sr: int = None) -> EmotionResult:
        """
        Predict emotion from audio data.
        
        Args:
            audio_data: Audio time series (mono)
            sr: Sample rate
            
        Returns:
            EmotionResult with predicted emotion and probabilities
        """
        if self.model is None:
            return EmotionResult("Unknown", 0.5, {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS})
        
        try:
            # Extract features
            features = self.extract_features(audio_data, sr)
            features = features.reshape(1, -1)
            
            # Predict
            predictions = self.model.predict(features, verbose=0)[0]
        except Exception as e:
            print(f"Error in prediction: {e}")
            predictions = np.ones(len(self.EMOTIONS)) / len(self.EMOTIONS)
        
        emotion_probs = {emotion: float(prob) for emotion, prob in zip(self.EMOTIONS, predictions)}
        emotion = self.EMOTIONS[np.argmax(predictions)]
        confidence = float(np.max(predictions))
        
        return EmotionResult(emotion, confidence, emotion_probs)
    
    def predict_batch(self, audio_batch: np.ndarray, sr: int = None) -> list:
        """
        Predict emotions for multiple audio samples.
        
        Args:
            audio_batch: Batch of audio samples
            sr: Sample rate
            
        Returns:
            List of EmotionResult objects
        """
        return [self.predict(audio, sr) for audio in audio_batch]
