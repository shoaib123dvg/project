import logging
import os
from datetime import datetime
from pathlib import Path

def setup_logger(name: str, log_dir: str = "./logs") -> logging.Logger:
    """
    Setup logger for the application.
    
    Args:
        name: Logger name
        log_dir: Directory to store log files
        
    Returns:
        Configured logger instance
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # File handler
    log_file = os.path.join(log_dir, f"emotion_recognition_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def load_config(config_path: str = "./configs/config.yaml") -> dict:
    """
    Load YAML configuration file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    import yaml
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}

def load_model_config(config_path: str = "./configs/model_config.json") -> dict:
    """
    Load JSON model configuration.
    
    Args:
        config_path: Path to model config file
        
    Returns:
        Model configuration dictionary
    """
    import json
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    except Exception as e:
        print(f"Error loading model config: {e}")
        return {}

class EmotionResult:
    """Data class for emotion recognition results."""
    
    def __init__(self, emotion: str, confidence: float, probabilities: dict = None):
        """
        Initialize emotion result.
        
        Args:
            emotion: Predicted emotion label
            confidence: Confidence score (0-1)
            probabilities: Dictionary of emotion probabilities
        """
        self.emotion = emotion
        self.confidence = confidence
        self.probabilities = probabilities or {}
        self.timestamp = datetime.now()
    
    def __repr__(self):
        return f"EmotionResult(emotion={self.emotion}, confidence={self.confidence:.2f})"
    
    def to_dict(self) -> dict:
        """Convert to dictionary format."""
        return {
            'emotion': self.emotion,
            'confidence': float(self.confidence),
            'probabilities': {k: float(v) for k, v in self.probabilities.items()},
            'timestamp': self.timestamp.isoformat()
        }
