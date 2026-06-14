"""
Real-time model improvement and fine-tuning.
Continuously improves emotion recognition accuracy.
"""

import numpy as np
import os
from pathlib import Path
from collections import deque
from datetime import datetime

class ModelFinetuner:
    """Fine-tune emotion models based on user corrections and feedback."""
    
    def __init__(self, max_samples: int = 1000):
        """
        Initialize fine-tuner.
        
        Args:
            max_samples: Maximum training samples to keep in memory
        """
        self.max_samples = max_samples
        self.facial_samples = deque(maxlen=max_samples)
        self.audio_samples = deque(maxlen=max_samples)
        self.text_samples = deque(maxlen=max_samples)
        
        # Track model performance
        self.performance_log = {
            'facial': [],
            'audio': [],
            'text': []
        }
        
        self.data_dir = Path("data/finetuning_data")
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def add_facial_sample(self, face_image: np.ndarray, emotion: str, confidence: float = 1.0):
        """
        Add facial training sample.
        
        Args:
            face_image: 48x48 grayscale face image
            emotion: Correct emotion label
            confidence: User confidence in this label
        """
        try:
            sample = {
                'image': face_image.astype('float32') / 255.0,
                'emotion': emotion,
                'confidence': confidence,
                'timestamp': datetime.now().isoformat()
            }
            self.facial_samples.append(sample)
            print(f"✅ Added facial training sample: {emotion}")
        except Exception as e:
            print(f"❌ Error adding facial sample: {e}")
    
    def add_audio_sample(self, features: np.ndarray, emotion: str, confidence: float = 1.0):
        """
        Add audio training sample.
        
        Args:
            features: Audio features (199 dimensional)
            emotion: Correct emotion label
            confidence: User confidence in this label
        """
        try:
            sample = {
                'features': features.astype('float32'),
                'emotion': emotion,
                'confidence': confidence,
                'timestamp': datetime.now().isoformat()
            }
            self.audio_samples.append(sample)
            print(f"✅ Added audio training sample: {emotion}")
        except Exception as e:
            print(f"❌ Error adding audio sample: {e}")
    
    def add_text_sample(self, text: str, emotion: str, confidence: float = 1.0):
        """
        Add text training sample.
        
        Args:
            text: Input text
            emotion: Correct emotion label
            confidence: User confidence in this label
        """
        try:
            sample = {
                'text': text,
                'emotion': emotion,
                'confidence': confidence,
                'timestamp': datetime.now().isoformat()
            }
            self.text_samples.append(sample)
            print(f"✅ Added text training sample: {emotion}")
        except Exception as e:
            print(f"❌ Error adding text sample: {e}")
    
    def fine_tune_facial_model(self, model, epochs: int = 5):
        """Fine-tune facial emotion model on collected samples."""
        try:
            if len(self.facial_samples) < 10:
                print(f"⚠️  Need at least 10 samples, have {len(self.facial_samples)}")
                return False
            
            import tensorflow as tf
            
            # Prepare data
            EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprised"]
            X = np.array([s['image'] for s in self.facial_samples])
            y_labels = [s['emotion'] for s in self.facial_samples]
            confidences = np.array([s['confidence'] for s in self.facial_samples])
            
            # One-hot encode
            y = np.zeros((len(y_labels), len(EMOTIONS)))
            for i, label in enumerate(y_labels):
                if label in EMOTIONS:
                    y[i, EMOTIONS.index(label)] = confidences[i]
            
            # Reshape for CNN
            X = X.reshape(-1, 48, 48, 1)
            
            # Fine-tune with low learning rate
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            history = model.fit(X, y, epochs=epochs, verbose=0, batch_size=16)
            accuracy = history.history['accuracy'][-1]
            
            self.performance_log['facial'].append({
                'timestamp': datetime.now().isoformat(),
                'accuracy': accuracy,
                'samples': len(self.facial_samples)
            })
            
            print(f"✅ Facial model fine-tuned. Accuracy: {accuracy:.2%}")
            return True
            
        except Exception as e:
            print(f"❌ Error fine-tuning facial model: {e}")
            return False
    
    def fine_tune_audio_model(self, model, epochs: int = 5):
        """Fine-tune audio emotion model on collected samples."""
        try:
            if len(self.audio_samples) < 10:
                print(f"⚠️  Need at least 10 samples, have {len(self.audio_samples)}")
                return False
            
            import tensorflow as tf
            
            EMOTIONS = ["Happy", "Sad", "Angry", "Neutral", "Calm", "Surprised", "Disgust", "Fear"]
            X = np.array([s['features'] for s in self.audio_samples])
            y_labels = [s['emotion'] for s in self.audio_samples]
            confidences = np.array([s['confidence'] for s in self.audio_samples])
            
            # One-hot encode
            y = np.zeros((len(y_labels), len(EMOTIONS)))
            for i, label in enumerate(y_labels):
                if label in EMOTIONS:
                    y[i, EMOTIONS.index(label)] = confidences[i]
            
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            history = model.fit(X, y, epochs=epochs, verbose=0, batch_size=16)
            accuracy = history.history['accuracy'][-1]
            
            self.performance_log['audio'].append({
                'timestamp': datetime.now().isoformat(),
                'accuracy': accuracy,
                'samples': len(self.audio_samples)
            })
            
            print(f"✅ Audio model fine-tuned. Accuracy: {accuracy:.2%}")
            return True
            
        except Exception as e:
            print(f"❌ Error fine-tuning audio model: {e}")
            return False
    
    def save_samples(self):
        """Save collected training samples to disk."""
        try:
            import json
            import pickle
            
            # Save facial samples
            if self.facial_samples:
                with open(self.data_dir / "facial_samples.pkl", 'wb') as f:
                    pickle.dump(list(self.facial_samples), f)
            
            # Save audio samples
            if self.audio_samples:
                with open(self.data_dir / "audio_samples.pkl", 'wb') as f:
                    pickle.dump(list(self.audio_samples), f)
            
            # Save text samples
            if self.text_samples:
                with open(self.data_dir / "text_samples.json", 'w') as f:
                    json.dump([s for s in self.text_samples], f, indent=2)
            
            print(f"✅ Saved training samples to {self.data_dir}")
            
        except Exception as e:
            print(f"❌ Error saving samples: {e}")
    
    def load_samples(self):
        """Load previously saved training samples."""
        try:
            import pickle
            import json
            
            if (self.data_dir / "facial_samples.pkl").exists():
                with open(self.data_dir / "facial_samples.pkl", 'rb') as f:
                    self.facial_samples = deque(pickle.load(f), maxlen=self.max_samples)
                print(f"✅ Loaded {len(self.facial_samples)} facial samples")
            
            if (self.data_dir / "audio_samples.pkl").exists():
                with open(self.data_dir / "audio_samples.pkl", 'rb') as f:
                    self.audio_samples = deque(pickle.load(f), maxlen=self.max_samples)
                print(f"✅ Loaded {len(self.audio_samples)} audio samples")
            
            if (self.data_dir / "text_samples.json").exists():
                with open(self.data_dir / "text_samples.json", 'r') as f:
                    samples = json.load(f)
                    self.text_samples = deque(samples, maxlen=self.max_samples)
                print(f"✅ Loaded {len(self.text_samples)} text samples")
            
        except Exception as e:
            print(f"⚠️  Could not load samples: {e}")
    
    def get_stats(self):
        """Get statistics on collected training data."""
        return {
            'facial_samples': len(self.facial_samples),
            'audio_samples': len(self.audio_samples),
            'text_samples': len(self.text_samples),
            'total_samples': len(self.facial_samples) + len(self.audio_samples) + len(self.text_samples),
            'performance_history': self.performance_log
        }
