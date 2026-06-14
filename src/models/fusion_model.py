import numpy as np
from typing import Dict, List, Optional
from src.utils.logger import EmotionResult

class EmotionFusionModel:
    """
    Fuse emotion predictions from multiple modalities.
    
    Combines facial, audio, and text emotion predictions using weighted averaging.
    """
    
    def __init__(self, weights: Dict[str, float] = None, 
                 emotion_mapping: Dict[str, str] = None,
                 use_smoothing: bool = True,
                 smoothing_window: int = 5):
        """
        Initialize fusion model.
        
        Args:
            weights: Dictionary with weights for each modality
                    e.g., {'facial': 0.4, 'audio': 0.35, 'text': 0.25}
            emotion_mapping: Map emotions from different modalities to unified set
            use_smoothing: Whether to smooth predictions over time
            smoothing_window: Window size for temporal smoothing
        """
        self.weights = weights or {
            'facial': 0.4,
            'audio': 0.35,
            'text': 0.25
        }
        
        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v/total_weight for k, v in self.weights.items()}
        
        self.emotion_mapping = emotion_mapping or {}
        self.use_smoothing = use_smoothing
        self.smoothing_window = smoothing_window
        self.emotion_history = []
        self.confidence_history = []
    
    def fuse(self, 
             facial_result: Optional[EmotionResult] = None,
             audio_result: Optional[EmotionResult] = None,
             text_result: Optional[EmotionResult] = None) -> EmotionResult:
        """
        Fuse emotion predictions from multiple modalities.
        
        Args:
            facial_result: EmotionResult from facial emotion recognizer
            audio_result: EmotionResult from audio emotion recognizer
            text_result: EmotionResult from text emotion analyzer
            
        Returns:
            Fused EmotionResult
        """
        # Collect available modalities
        results = {}
        if facial_result is not None:
            results['facial'] = facial_result
        if audio_result is not None:
            results['audio'] = audio_result
        if text_result is not None:
            results['text'] = text_result
        
        if not results:
            return EmotionResult("Unknown", 0.0, {})
        
        # Get all emotion classes from available results
        all_emotions = set()
        for result in results.values():
            if result.probabilities:
                all_emotions.update(result.probabilities.keys())
        
        if not all_emotions:
            # Fallback to first available emotion
            first_result = list(results.values())[0]
            return first_result
        
        all_emotions = list(all_emotions)
        
        # Create probability vectors
        fused_probs = {emotion: 0.0 for emotion in all_emotions}
        total_weight = 0.0
        
        for modality, result in results.items():
            weight = self.weights.get(modality, 1.0 / len(results))
            total_weight += weight
            
            if result.probabilities:
                for emotion, prob in result.probabilities.items():
                    mapped_emotion = self.emotion_mapping.get(f"{modality}_{emotion}", emotion)
                    if mapped_emotion in fused_probs:
                        fused_probs[mapped_emotion] += weight * prob
        
        # Normalize
        if total_weight > 0:
            fused_probs = {e: p/total_weight for e, p in fused_probs.items()}
        
        # Find primary emotion
        primary_emotion = max(fused_probs, key=fused_probs.get)
        confidence = fused_probs[primary_emotion]
        
        # Apply temporal smoothing if enabled
        if self.use_smoothing:
            primary_emotion, confidence = self._apply_smoothing(
                primary_emotion, confidence
            )
        
        return EmotionResult(primary_emotion, confidence, fused_probs)
    
    def _apply_smoothing(self, emotion: str, confidence: float) -> tuple:
        """
        Apply temporal smoothing to emotions.
        
        Args:
            emotion: Current predicted emotion
            confidence: Current confidence score
            
        Returns:
            Smoothed emotion and confidence
        """
        self.emotion_history.append(emotion)
        self.confidence_history.append(confidence)
        
        # Keep only last N frames
        if len(self.emotion_history) > self.smoothing_window:
            self.emotion_history = self.emotion_history[-self.smoothing_window:]
            self.confidence_history = self.confidence_history[-self.smoothing_window:]
        
        # Majority voting for emotion
        from collections import Counter
        emotion_counts = Counter(self.emotion_history)
        smoothed_emotion = emotion_counts.most_common(1)[0][0]
        
        # Average confidence
        smoothed_confidence = np.mean(self.confidence_history)
        
        return smoothed_emotion, smoothed_confidence
    
    def set_weights(self, weights: Dict[str, float]):
        """
        Update fusion weights.
        
        Args:
            weights: New weights dictionary
        """
        self.weights = weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v/total_weight for k, v in self.weights.items()}
    
    def clear_history(self):
        """Clear emotion and confidence history."""
        self.emotion_history = []
        self.confidence_history = []
    
    def get_stats(self) -> Dict:
        """
        Get statistics about fusion history.
        
        Returns:
            Dictionary with statistics
        """
        if not self.emotion_history:
            return {}
        
        from collections import Counter
        emotion_counts = Counter(self.emotion_history)
        
        return {
            'total_frames': len(self.emotion_history),
            'emotion_distribution': dict(emotion_counts),
            'avg_confidence': np.mean(self.confidence_history),
            'std_confidence': np.std(self.confidence_history),
            'min_confidence': np.min(self.confidence_history),
            'max_confidence': np.max(self.confidence_history),
            'most_common_emotion': emotion_counts.most_common(1)[0][0] if emotion_counts else 'Unknown',
        }
