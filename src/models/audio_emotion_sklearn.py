"""
Audio emotion recognition using scikit-learn (CPU-compatible).
Works on ANY CPU without special CPU instructions.
"""

import numpy as np
import librosa
import joblib
from pathlib import Path
from typing import Dict, Tuple
from src.utils.logger import EmotionResult
from src.utils.data_processing import extract_audio_features
import os

class AudioEmotionRecognizer:
    """Audio emotion recognition using sklearn MLP classifier."""
    
    EMOTIONS = ["Happy", "Sad", "Angry", "Neutral", "Calm", "Surprised", "Disgust", "Fear"]
    SAMPLE_RATE = 16000
    
    def __init__(self, use_pretrained: bool = True, model_path: str = None):
        """Initialize audio emotion recognizer."""
        self.use_pretrained = use_pretrained
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.sample_rate = self.SAMPLE_RATE
        self._initialize_model()
    
    def _initialize_model(self):
        """Load pre-trained sklearn model."""
        sklearn_model_path = Path(__file__).parent.parent.parent / "data/trained_models/audio_emotion_sklearn.pkl"
        sklearn_scaler_path = Path(__file__).parent.parent.parent / "data/trained_models/audio_scaler.pkl"
        
        try:
            if sklearn_model_path.exists() and sklearn_scaler_path.exists():
                self.model = joblib.load(sklearn_model_path)
                self.scaler = joblib.load(sklearn_scaler_path)
                print("✅ Loaded pre-trained audio emotion model (sklearn)")
                return
        except Exception as e:
            print(f"⚠️  Could not load sklearn model: {e}")
        
        print("⚠️  Using feature-based audio emotion analysis")
    
    def extract_features(self, audio_data: np.ndarray, sr: int = None) -> np.ndarray:
        """Extract audio features for emotion recognition."""
        if sr is None:
            sr = self.sample_rate
        
        if sr != self.sample_rate:
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=self.sample_rate)
            sr = self.sample_rate
        
        features = []
        
        # MFCC features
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
        spec_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sr)
        features.append(spec_rolloff.mean())
        features.append(spec_rolloff.std())
        
        # RMS energy
        rms = librosa.feature.rms(y=audio_data)
        features.append(rms.mean())
        features.append(rms.std())
        
        # Chroma STFT
        chroma_stft = librosa.feature.chroma_stft(y=audio_data, sr=sr)
        features.append(chroma_stft.mean())
        features.append(chroma_stft.std())
        
        # Chroma CQT
        chroma_cqt = librosa.feature.chroma_cqt(y=audio_data, sr=sr)
        features.append(chroma_cqt.mean())
        features.append(chroma_cqt.std())
        
        # Tempogram
        onset_env = librosa.onset.onset_strength(y=audio_data, sr=sr)
        features.append(np.mean(onset_env))
        
        # Spectral contrast
        spec_contrast = librosa.feature.spectral_contrast(y=audio_data, sr=sr)
        features.extend(spec_contrast.mean(axis=1))
        features.extend(spec_contrast.std(axis=1))
        
        # Tonnetz
        tonnetz = librosa.feature.tonnetz(y=audio_data, sr=sr)
        features.extend(tonnetz.mean(axis=1))
        features.extend(tonnetz.std(axis=1))
        
        # Poly features
        poly_features = librosa.feature.poly_features(y=audio_data, sr=sr)
        features.extend(poly_features.mean(axis=1))
        features.extend(poly_features.std(axis=1))
        
        return np.array(features, dtype=np.float32)
    
    def _predict_emotion_from_features(self, features: np.ndarray) -> dict:
        """Predict emotion based on audio features using heuristics."""
        try:
            mfcc_energy = np.mean(features[0:13]) if len(features) > 13 else 0.5
            mfcc_variance = np.mean(features[13:26]) if len(features) > 26 else 0.5
            zcr_mean = features[26] if len(features) > 26 else 0.5
            rms_energy = features[30] if len(features) > 30 else 0.5
            
            emotion_scores = {}
            emotion_scores["Happy"] = (mfcc_energy * 0.4 + mfcc_variance * 0.3 + rms_energy * 0.3) * 1.2
            emotion_scores["Sad"] = (1 - mfcc_energy) * 0.4 + (1 - mfcc_variance) * 0.3 + (1 - rms_energy) * 0.3
            emotion_scores["Angry"] = (mfcc_variance * 0.3 + zcr_mean * 0.4 + rms_energy * 0.3) * 1.3
            emotion_scores["Calm"] = (1 - mfcc_variance) * 0.5 + (1 - rms_energy) * 0.5
            emotion_scores["Neutral"] = 0.5
            emotion_scores["Surprised"] = (mfcc_energy * 0.3 + mfcc_variance * 0.4 + zcr_mean * 0.3) * 1.1
            emotion_scores["Disgust"] = (1 - mfcc_energy) * 0.3 + mfcc_variance * 0.4 + zcr_mean * 0.3
            emotion_scores["Fear"] = (mfcc_variance * 0.5 + zcr_mean * 0.3 + abs(rms_energy - 0.5) * 0.2) * 1.2
            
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
        """Predict emotion from audio data."""
        if audio_data is None or len(audio_data) == 0:
            return EmotionResult("Unknown", 0.5, {e: 1.0/len(self.EMOTIONS) for e in self.EMOTIONS})
        
        try:
            features = self.extract_features(audio_data, sr)
            
            # Try to use sklearn model
            if self.model is not None and self.scaler is not None:
                features_scaled = self.scaler.transform([features])
                proba = self.model.predict_proba(features_scaled)[0]
            else:
                # Fall back to feature-based
                emotion_scores = self._predict_emotion_from_features(features)
                proba = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        except Exception as e:
            print(f"Error in prediction: {e}")
            emotion_scores = {e: 1.0 / len(self.EMOTIONS) for e in self.EMOTIONS}
            proba = np.array([emotion_scores.get(e, 0.1) for e in self.EMOTIONS])
        
        # Normalize
        proba = np.maximum(proba, 0.05)
        proba = proba / proba.sum()
        
        emotion_probs = {emotion: float(prob) for emotion, prob in zip(self.EMOTIONS, proba)}
        emotion = self.EMOTIONS[np.argmax(proba)]
        confidence = float(np.max(proba))
        
        return EmotionResult(emotion, confidence, emotion_probs)
    
    def predict_batch(self, audio_batch: list, sr: int = None) -> list:
        """Predict emotions for multiple audio samples."""
        return [self.predict(audio, sr) for audio in audio_batch]
