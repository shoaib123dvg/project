# Multimodal Emotion Recognition System

A comprehensive real-time emotion recognition system that analyzes emotions through three modalities: **facial expressions**, **audio/speech**, and **text input**.

## Features

### 🎥 Facial Expression Recognition

- Real-time face detection using Haar Cascade
- Deep learning-based emotion classification (CNN)
- Support for multiple faces in a single frame
- 7 emotion classes: Happy, Sad, Angry, Surprised, Neutral, Disgust, Fear

### 🔊 Audio Emotion Recognition

- Real-time microphone input processing
- Advanced acoustic feature extraction (MFCC, spectral features, prosody)
- Transformer-based emotion classification
- 8 emotion classes: Happy, Sad, Angry, Neutral, Calm, Surprised, Disgust, Fear

### 📝 Text Emotion Analysis

- Multi-class emotion detection from text input
- Transformer-based NLP models (DistilBERT)
- Real-time text processing
- Sentiment analysis integration

### 🔗 Multimodal Fusion

- Intelligent fusion of predictions from all three modalities
- Configurable weighted averaging
- Temporal smoothing for stable predictions
- Confidence scoring and probability distribution

### 🖥️ Desktop GUI

- PyQt5-based user interface
- Real-time video display
- Emotion probability visualization
- Adjustable fusion weights
- Statistics and performance monitoring

## Installation

### Prerequisites

- Python 3.9 or higher
- CUDA 11.0+ (optional, for GPU acceleration)

### Setup Steps

1. **Clone or navigate to the project directory**

   ```bash
   cd path/to/project
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # or
   source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Download pre-trained models** (automatic on first run)
   The system will automatically download required models from HuggingFace.
python src/main.py
5. **Run the application**
   ```bash
   
   ```

## Usage

### GUI Application

1. Launch the application: `python src/main.py`
2. Click **Start** to begin real-time emotion recognition
3. The system will:
   - Capture video from your webcam
   - Analyze facial expressions
   - Monitor audio input (when enabled)
   - Accept text for sentiment analysis
4. Adjust fusion weights in the **Settings** panel
5. Click **Stop** to end the session

### Programmatic Usage

```python
from src.models.facial_emotion import FacialEmotionRecognizer
from src.models.audio_emotion import AudioEmotionRecognizer
from src.models.text_emotion import TextEmotionAnalyzer
from src.models.fusion_model import EmotionFusionModel
import cv2
import librosa

# Initialize models
facial = FacialEmotionRecognizer()
audio = AudioEmotionRecognizer()
text = TextEmotionAnalyzer()
fusion = EmotionFusionModel()

# Process video frame
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
facial_result = facial.predict(frame)

# Process audio
audio_data, sr = librosa.load('audio.wav')
audio_result = audio.predict(audio_data, sr)

# Process text
text_result = text.predict("I am very happy!")

# Fuse predictions
fused = fusion.fuse(facial_result, audio_result, text_result)
print(f"Emotion: {fused.emotion}, Confidence: {fused.confidence:.2%}")
```

## Configuration

### config.yaml

Edit `configs/config.yaml` to customize:

- **Model settings**: Confidence thresholds, emotion classes
- **Fusion weights**: Relative importance of each modality
- **Camera settings**: Frame rate, resolution, face detection parameters
- **Audio settings**: Sample rate, chunk duration, microphone device
- **GUI settings**: Theme, update interval, statistics display
- **Performance**: GPU usage, batch size, thread count

Example:

```yaml
fusion:
  weights:
    facial: 0.4
    audio: 0.35
    text: 0.25
  smoothing: true
  smoothing_window: 5
```

## Project Structure

```
project/
├── src/
│   ├── models/                 # ML model implementations
│   │   ├── facial_emotion.py   # CNN-based facial emotion
│   │   ├── audio_emotion.py    # Acoustic feature + NN
│   │   ├── text_emotion.py     # Transformer-based NLP
│   │   └── fusion_model.py     # Multimodal fusion
│   ├── gui/                    # PyQt5 user interface
│   │   ├── main_window.py      # Main application window
│   │   └── widgets.py          # UI components
│   ├── utils/                  # Utility functions
│   │   ├── logger.py           # Logging and configuration
│   │   ├── data_processing.py  # Data preprocessing
│   │   └── visualization.py    # Result visualization
│   └── main.py                 # Application entry point
├── configs/
│   ├── config.yaml             # Main configuration
│   └── model_config.json       # Model parameters
├── data/
│   ├── trained_models/         # Pre-trained weights
│   ├── sample_videos/          # Test videos
│   └── outputs/                # Results and recordings
├── logs/                       # Application logs
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── .gitignore

```

## Performance Metrics

| Modality   | Dataset      | Accuracy | Notes              |
| ---------- | ------------ | -------- | ------------------ |
| Facial     | FER2013      | 65-70%   | ~7 emotion classes |
| Audio      | RAVDESS      | 70-75%   | ~8 emotion classes |
| Text       | Multi-source | 80-85%   | Transformer-based  |
| Multimodal | Custom       | 85-90%   | Fusion strategy    |

## Requirements

### Core Dependencies

- **TensorFlow/Keras**: Deep learning framework
- **PyTorch**: Alternative deep learning (optional)
- **OpenCV**: Computer vision tasks
- **Librosa**: Audio processing
- **Transformers**: NLP models
- **PyQt5**: GUI framework

### Data Requirements

- Camera/Webcam: For facial emotion recognition
- Microphone: For audio emotion recognition
- Text Input: For text emotion analysis

## Troubleshooting

### Camera Issues

- Ensure camera permissions are granted
- Close other applications using the camera
- Try restarting the application

### Audio Issues

- Check audio device in `configs/config.yaml`
- Verify microphone is working and selected
- Adjust audio chunk duration if needed

### GPU Support

To enable CUDA acceleration:

```bash
pip install tensorflow-gpu
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Model Download Issues

- Check internet connection
- Try manually downloading models from [HuggingFace](https://huggingface.co/models)
- Set `download_pretrained: false` in config.yaml if using local models

## Advanced Usage

### Custom Model Training

1. Prepare dataset in format: `emotion_label/sample_data`
2. Modify model architecture in respective module
3. Implement training loop
4. Save trained weights to `data/trained_models/`

### Real-Time Results Export

Enable in `config.yaml`:

```yaml
recording:
  enabled: true
  output_format: "mp4"
  save_intermediate_results: true
```

### Extend with New Modalities

1. Create new recognizer class inheriting from base class
2. Implement `predict()` method returning `EmotionResult`
3. Add to fusion model with appropriate weight
4. Update GUI to display results

## Performance Optimization

- Use GPU acceleration for faster inference
- Reduce frame rate for lower resource usage
- Enable temporal smoothing for stability
- Adjust batch sizes in `model_config.json`

## Future Enhancements

- [ ] Real-time emotion intensity estimation
- [ ] Multi-speaker emotion detection
- [ ] Custom model training interface
- [ ] Web application version
- [ ] Mobile app integration
- [ ] Cloud deployment
- [ ] Real-time emotion visualization dashboard
- [ ] Export predictions to various formats

## Research References

- **Facial**: [FER2013 Dataset](https://www.kaggle.com/datasets/msambare/fer2013)
- **Audio**: [RAVDESS Dataset](https://zenodo.org/record/1188976)
- **Text**: [HuggingFace Models](https://huggingface.co/models)
- **Fusion**: [Multimodal Learning Survey](https://arxiv.org/abs/1410.5867)

## License

MIT License - feel free to use this project for personal or commercial purposes.

## Support

For issues, questions, or contributions:

1. Check the [troubleshooting guide](#troubleshooting)
2. Review logs in `logs/` directory
3. Create an issue on the project repository
4. Contact maintainers

## Acknowledgments

- OpenCV, TensorFlow, and PyTorch communities
- HuggingFace for pre-trained models
- FER2013 and RAVDESS dataset creators
- PyQt5 framework

---

**Last Updated**: 2024
**Version**: 1.0.0
