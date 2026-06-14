import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, List

def resize_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize image to target size.
    
    Args:
        image: Input image
        target_size: Target (height, width)
        
    Returns:
        Resized image
    """
    return cv2.resize(image, (target_size[1], target_size[0]))

def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] range.
    
    Args:
        image: Input image
        
    Returns:
        Normalized image
    """
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    if image.max() > 1:
        image = image / 255.0
    return image

def extract_face(image: np.ndarray, face_cascade_path: str = None) -> List[np.ndarray]:
    """
    Extract faces from image using Haar Cascade.
    
    Args:
        image: Input image
        face_cascade_path: Path to face cascade XML
        
    Returns:
        List of face images
    """
    if face_cascade_path is None:
        face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    face_images = []
    for (x, y, w, h) in faces:
        face = image[y:y+h, x:x+w]
        face_images.append(face)
    
    return face_images

def extract_audio_features(audio_data: np.ndarray, sr: int = 16000) -> dict:
    """
    Extract audio features using librosa.
    
    Args:
        audio_data: Audio time series
        sr: Sample rate
        
    Returns:
        Dictionary of audio features
    """
    import librosa
    
    features = {}
    
    # MFCC features
    mfcc = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
    features['mfcc_mean'] = mfcc.mean(axis=1)
    features['mfcc_std'] = mfcc.std(axis=1)
    
    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(audio_data)
    features['zcr_mean'] = zcr.mean()
    features['zcr_std'] = zcr.std()
    
    # Spectral features
    spec = librosa.feature.melspectrogram(y=audio_data, sr=sr)
    features['spectral_centroid'] = librosa.feature.spectral_centroid(y=audio_data, sr=sr).mean()
    features['spectral_rolloff'] = librosa.feature.spectral_rolloff(y=audio_data, sr=sr).mean()
    
    # RMS Energy
    rms = librosa.feature.rms(y=audio_data)
    features['rms_mean'] = rms.mean()
    features['rms_std'] = rms.std()
    
    # Chroma features
    chroma = librosa.feature.chroma_stft(y=audio_data, sr=sr)
    features['chroma_mean'] = chroma.mean(axis=1)
    features['chroma_std'] = chroma.std(axis=1)
    
    return features

def preprocess_text(text: str) -> str:
    """
    Preprocess text for emotion analysis.
    
    Args:
        text: Input text
        
    Returns:
        Preprocessed text
    """
    import re
    from nltk.corpus import stopwords
    import nltk
    
    # Download required NLTK data
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

class FeatureScaler:
    """Scale features to [0, 1] range."""
    
    def __init__(self):
        self.min_vals = None
        self.max_vals = None
    
    def fit(self, data: np.ndarray):
        """Fit scaler to data."""
        self.min_vals = data.min(axis=0)
        self.max_vals = data.max(axis=0)
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using fitted parameters."""
        if self.min_vals is None or self.max_vals is None:
            raise ValueError("Scaler not fitted yet")
        return (data - self.min_vals) / (self.max_vals - self.min_vals + 1e-8)
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform data."""
        self.fit(data)
        return self.transform(data)
