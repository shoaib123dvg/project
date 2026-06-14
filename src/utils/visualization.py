import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List

class EmotionVisualizer:
    """Visualize emotion recognition results."""
    
    @staticmethod
    def plot_emotion_distribution(emotions_probs: Dict[str, float], title: str = "Emotion Distribution"):
        """
        Plot emotion probability distribution.
        
        Args:
            emotions_probs: Dictionary of emotion probabilities
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        emotions = list(emotions_probs.keys())
        probabilities = list(emotions_probs.values())
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(emotions)))
        bars = ax.bar(emotions, probabilities, color=colors)
        
        ax.set_ylabel('Probability')
        ax.set_title(title)
        ax.set_ylim([0, 1])
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_multimodal_comparison(facial_probs: Dict[str, float], 
                                   audio_probs: Dict[str, float],
                                   text_probs: Dict[str, float]):
        """
        Compare emotion probabilities across modalities.
        
        Args:
            facial_probs: Facial emotion probabilities
            audio_probs: Audio emotion probabilities
            text_probs: Text emotion probabilities
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        datasets = [
            (facial_probs, "Facial", axes[0]),
            (audio_probs, "Audio", axes[1]),
            (text_probs, "Text", axes[2])
        ]
        
        for probs, title, ax in datasets:
            emotions = list(probs.keys())
            probabilities = list(probs.values())
            
            colors = plt.cm.Set3(np.linspace(0, 1, len(emotions)))
            ax.bar(emotions, probabilities, color=colors)
            ax.set_ylabel('Probability')
            ax.set_title(f'{title} Emotions')
            ax.set_ylim([0, 1])
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_temporal_emotion(emotion_history: List[str], window_size: int = 30):
        """
        Plot emotion over time.
        
        Args:
            emotion_history: List of predicted emotions over time
            window_size: Number of frames to display
        """
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Use recent history
        history = emotion_history[-window_size:] if len(emotion_history) > window_size else emotion_history
        
        # Map emotions to numeric values for visualization
        emotion_map = {e: i for i, e in enumerate(set(history))}
        numeric_history = [emotion_map[e] for e in history]
        
        ax.plot(numeric_history, marker='o', linestyle='-')
        ax.set_ylabel('Emotion')
        ax.set_xlabel('Frame')
        ax.set_title('Emotion Variation Over Time')
        ax.set_yticks(list(emotion_map.values()))
        ax.set_yticklabels(list(emotion_map.keys()))
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_confidence_over_time(confidences: List[float], window_size: int = 30):
        """
        Plot confidence score over time.
        
        Args:
            confidences: List of confidence scores
            window_size: Number of frames to display
        """
        fig, ax = plt.subplots(figsize=(12, 4))
        
        history = confidences[-window_size:] if len(confidences) > window_size else confidences
        
        ax.plot(history, marker='o', linestyle='-', color='green')
        ax.fill_between(range(len(history)), history, alpha=0.3, color='green')
        ax.set_ylabel('Confidence')
        ax.set_xlabel('Frame')
        ax.set_title('Prediction Confidence Over Time')
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        return fig
