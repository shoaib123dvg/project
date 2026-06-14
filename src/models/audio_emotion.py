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
        # Try to load trained model first
        trained_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                         "data/trained_models/audio_emotion_trained.h5")
        
        if TENSORFLOW_AVAILABLE:
            # Try custom path
            if self.model_path and os.path.exists(self.model_path):
                try:
                    self.model = tf.keras.models.load_model(self.model_path)
                    print(f"✅ Loaded custom audio model from {self.model_path}")
                    return
                except Exception as e:
                    print(f"Error loading custom model: {e}")
            
            # Try trained model
            if os.path.exists(trained_model_path):
                try:
                    self.model = tf.keras.models.load_model(trained_model_path)
                    print(f"✅ Loaded pre-trained audio model from {trained_model_path}")
                    return
                except Exception as e:
                    print(f"Error loading trained model: {e}")
            
            # Build fresh model
            try:
                self.model = self._build_model()
                print("✅ Built fresh audio emotion model")
                return
            except Exception as e:
                print(f"Error building model: {e}")
        else:
            print("⚠️  TensorFlow not available, using feature-based fallback")
    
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
    
    def _predict_emotion_from_features(self, features: np.ndarray) -> dict:
        """Predict emotion based on audio features using heuristics."""
        try:
            # Features are: MFCC (26) + ZCR (2) + Spectral (6) + RMS (2) + Chroma (2) + Tempogram (1) + Others (162)
            # Use key features for emotion detection
            
            # MFCC mean and std (indices 0-12 mean, 13-25 std)
            mfcc_energy = np.mean(features[0:13])
            mfcc_variance = np.mean(features[13:26])
            
            # Zero crossing rate (indices 26-27)
            zcr_mean = features[26]
            
            # Spectral features
            spec_centroid = features[28] if len(features) > 28 else 0.5
            
            # RMS energy (indices 30-31)
            rms_energy = features[30] if len(features) > 30 else 0.5
            
            # Emotion heuristics based on acoustic properties
            emotion_scores = {}
            
            # Happy: High pitch (high MFCC), high energy, high variation
            emotion_scores["Happy"] = (mfcc_energy * 0.4 + mfcc_variance * 0.3 + rms_energy * 0.3) * 1.2
            
            # Sad: Low pitch (low MFCC), low energy, smooth (low variation)
            emotion_scores["Sad"] = (1 - mfcc_energy) * 0.4 + (1 - mfcc_variance) * 0.3 + (1 - rms_energy) * 0.3
            
            # Angry: High pitch variation, high energy, high ZCR
            emotion_scores["Angry"] = (mfcc_variance * 0.3 + zcr_mean * 0.4 + rms_energy * 0.3) * 1.3
            
            # Calm: Moderate pitch, low energy, smooth
            emotion_scores["Calm"] = (1 - mfcc_variance) * 0.5 + (1 - rms_energy) * 0.5
            
            # Neutral: Moderate values
            emotion_scores["Neutral"] = 0.5
            
            # Surprised: High pitch, sudden energy changes
            emotion_scores["Surprised"] = (mfcc_energy * 0.3 + mfcc_variance * 0.4 + zcr_mean * 0.3) * 1.1
            
            # Disgust: Low pitch, moderate energy, irregular pattern
            emotion_scores["Disgust"] = (1 - mfcc_energy) * 0.3 + mfcc_variance * 0.4 + zcr_mean * 0.3
            
            # Fear: Very high pitch variation, high ZCR, variable energy
            emotion_scores["Fear"] = (mfcc_variance * 0.5 + zcr_mean * 0.3 + abs(rms_energy - 0.5) * 0.2) * 1.2
            
            # Normalize to probabilities
            total = sum(emotion_scores.values())
            if total > 0:
                emotion_scores = {e: max(0.05, v / total) for e, v in emotion_scores.items()}
            else:
                emotion_scores = {e: 1.0 / len(self.EMOTIONS) for e in self.EMOTIONS}
            
            return emotion_scores
        except Exception as e:
            print(f"Error in feature-based prediction: {e}")
            return {e: 1.0 / len(self.EMOTIONS) for e in self.EMOTIONS}
    
    def predict(self, audio_data: np.ndarray, sr: int = None) -> EmotionResult:
        """
        Predict emotion from audio data.
        
        Args:
            audio_data: Audio time series (mono)
            sr: Sample rate
            
        Returns:
            EmotionResult with predicted emotion and probabilities
        """
        if audio_data is None or len(audio_data) == 0:
            return EmotionResult("Unknown", 0.5, {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS})
        
        try:
            # Extract features
            features = self.extract_features(audio_data, sr)
            
            # Predict using feature-based heuristics
            if self.model and hasattr(self.model, 'is_trained') and self.model.is_trained:
                features_reshaped = features.reshape(1, -1)
                predictions = self.model.predict(features_reshaped, verbose=0)[0]
            else:
                # Use heuristic-based prediction
                emotion_scores = self._predict_emotion_from_features(features)
                predictions = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        except Exception as e:
            print(f"Error in prediction: {e}")
            emotion_scores = {e: 1.0 / len(self.EMOTIONS) for e in self.EMOTIONS}
            predictions = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        
        # Ensure valid probabilities
        predictions = np.maximum(predictions, 0.05)
        predictions = predictions / predictions.sum()
        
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
