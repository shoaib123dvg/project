# Real-Time Multimodal Emotion Recognition System

## Project Overview

A comprehensive real-time emotion recognition system that analyzes emotions through three modalities:

- **Facial Expressions**: Using deep learning on video frames
- **Audio/Speech**: Analyzing tone, pitch, and acoustic features
- **Text**: Sentiment and emotion analysis from user input

## Technology Stack

- **Language**: Python 3.9+
- **ML Frameworks**: TensorFlow/Keras, PyTorch
- **Computer Vision**: OpenCV
- **Audio Processing**: librosa, soundfile
- **NLP**: Hugging Face Transformers, NLTK
- **GUI**: PyQt5
- **Data Processing**: NumPy, Pandas, Scikit-learn

## Project Structure

````
project/
├── src/
│   ├── models/              # ML model implementations
│   │   ├── facial_emotion.py
│   │   ├── audio_emotion.py
│   │   ├── text_emotion.py
│   │   └── fusion_model.py
│   ├── gui/                 # User interface
│   │   ├── main_window.py
│   │   ├── widgets.py
│   │   └── styles.py
│   ├── utils/               # Utility functions
│   │   ├── data_processing.py
│   │   ├── visualization.py
│   │   └── logger.py
│   └── main.py              # Entry point
├── configs/
│   ├── config.yaml          # Main configuration
│   └── model_config.json    # Model parameters
├── data/
│   ├── sample_videos/       # Sample test videos
│   └── trained_models/      # Pre-trained model weights
├── requirements.txt         # Python dependencies
├── README.md               # Documentation
└── .gitignore

## Setup Instructions

### Step 1: Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate
````

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download Pre-trained Models

Models will be downloaded automatically on first run:

- FER2013-based facial emotion model
- Wav2Vec for audio emotion
- DistilBERT for text emotion

### Step 4: Run Application

```bash
python src/main.py
```

## Features Implemented

### 1. Facial Emotion Recognition

- Real-time face detection and emotion classification
- Support for multiple faces in frame
- Emotions: Happy, Sad, Angry, Surprised, Neutral, Disgust, Fear

### 2. Audio Emotion Recognition

- Real-time microphone input analysis
- Acoustic feature extraction (MFCC, prosody)
- Emotions: Happy, Sad, Angry, Neutral, Calm, Surprised, Disgust, Fear

### 3. Text Emotion Analysis

- Multi-class emotion detection
- Sentiment analysis
- Real-time text input processing

### 4. Multimodal Fusion

- Weighted combination of all three modalities
- Confidence scoring
- Emotion probability distribution

### 5. Desktop GUI

- Real-time video capture
- Emotion visualization with charts
- Audio waveform display
- Text input interface
- Result aggregation and reporting

## Configuration

Edit `configs/config.yaml` to customize:

- Model confidence thresholds
- Fusion weights
- Camera settings
- Audio parameters
- Output settings

## Usage

### Basic Usage

```python
from src.models import FacialEmotionRecognizer, AudioEmotionRecognizer, TextEmotionAnalyzer
from src.models import EmotionFusionModel

facial = FacialEmotionRecognizer()
audio = AudioEmotionRecognizer()
text = TextEmotionAnalyzer()
fusion = EmotionFusionModel([facial, audio, text])

# Process inputs
facial_emotion = facial.predict(frame)
audio_emotion = audio.predict(audio_data)
text_emotion = text.predict(text_input)

# Fuse predictions
final_emotion = fusion.predict(facial_emotion, audio_emotion, text_emotion)
```

### GUI Application

Run `python src/main.py` to launch the desktop application with intuitive controls.

## Performance Metrics

Models are evaluated on:

- **Facial**: FER2013 dataset (7 emotion classes)
- **Audio**: RAVDESS dataset (8 emotion classes)
- **Text**: Various emotion datasets

Expected accuracies after training:

- Facial: 65-70%
- Audio: 70-75%
- Text: 80-85%
- Multimodal: 85-90%

## Troubleshooting

### GPU Support

For CUDA acceleration:

```bash
pip install tensorflow-gpu
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Camera Issues

Ensure camera permissions are granted and camera is not in use by other applications.

### Audio Issues

Check audio input device settings in `configs/config.yaml` and system audio settings.

## Future Enhancements

- Real-time emotion intensity estimation
- Multi-speaker emotion detection
- Custom model training interface
- Export predictions to various formats
- Cloud deployment options
- Mobile app integration

## References

- FER2013 Dataset: https://www.kaggle.com/datasets/msambare/fer2013
- RAVDESS Dataset: https://zenodo.org/record/1188976
- Hugging Face Models: https://huggingface.co/models

## License

MIT License

## Support

For issues and questions, create an issue on the project repository.
