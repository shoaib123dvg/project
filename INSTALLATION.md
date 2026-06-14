# Installation and Usage Guide

## System Requirements

- **OS**: Windows, macOS, or Linux
- **Python**: 3.9 or higher
- **RAM**: 4GB minimum (8GB recommended for GPU)
- **GPU**: Optional (CUDA 11.0+ for acceleration)
- **Hardware**: Webcam and microphone

## Step 1: Clone/Setup Project

```bash
# Navigate to project directory
cd "d:\my work stuff\project"
```

## Step 2: Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: First installation may take 5-10 minutes as models are downloaded.

## Step 4: Validate Setup (Optional)

```bash
python validate_setup.py
```

This will verify:

- Python version
- All required packages installed
- Project structure intact
- Configuration files present

## Step 5: Run Application

```bash
python src/main.py
```

## First-Time Setup

1. **Model Download**: On first run, the system will automatically download:
   - Facial emotion recognition model
   - Audio emotion recognition features extractor
   - Text emotion classification model

2. **Permissions**: Grant system permissions when prompted:
   - Camera access
   - Microphone access

3. **Initialization**: Wait for models to load (may take 30-60 seconds)

## Usage

### Main Features

1. **Click Start** - Begin real-time emotion recognition
2. **Video Feed** - Automatic facial emotion detection
3. **Audio Input** - Real-time microphone analysis
4. **Text Input** - Type text for emotion analysis
5. **Adjust Weights** - Use sliders for modality importance
6. **Statistics** - View performance metrics

### Keyboard Shortcuts (Future)

| Key     | Action          |
| ------- | --------------- |
| `Space` | Start/Stop      |
| `S`     | Show Statistics |
| `Q`     | Quit            |
| `R`     | Reset           |

## GPU Acceleration (Optional)

For faster processing on NVIDIA GPU:

```bash
# Install CUDA-enabled TensorFlow
pip install tensorflow-gpu

# Or for PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Update `configs/config.yaml`:

```yaml
models:
  use_gpu: true
  device: "cuda"
```

## Troubleshooting

### ModuleNotFoundError

**Problem**: `ModuleNotFoundError: No module named 'PyQt5'`

**Solution**:

```bash
pip install PyQt5
# Or reinstall all dependencies
pip install -r requirements.txt
```

### Camera Not Found

**Problem**: Camera feed doesn't appear

**Solution**:

1. Check if another application is using the camera
2. Verify camera permissions in system settings
3. Try different camera device in `configs/config.yaml`:
   ```yaml
   facial:
     camera_id: 0 # Try 1, 2, etc.
   ```

### Out of Memory

**Problem**: CUDA out of memory error

**Solution**:

1. Reduce batch size in `configs/model_config.json`
2. Disable GPU: Set `use_gpu: false` in config
3. Close other applications

### Slow Performance

**Problem**: Low FPS or lagging

**Solution**:

1. Reduce frame rate in config (target: 15-20 FPS)
2. Disable unnecessary modalities
3. Enable GPU acceleration
4. Close background applications

### Models Not Downloading

**Problem**: "Error downloading models"

**Solution**:

1. Check internet connection
2. Verify HuggingFace access
3. Set `download_pretrained: false` and provide local models
4. Check logs in `logs/` directory

## Configuration Tips

### For Best Results

**Facial Recognition**:

- Good lighting (natural light preferred)
- Face clearly visible
- Distance: 30-60 cm from camera

**Audio Recognition**:

- Quiet background
- Clear speech
- Normal speaking volume

**Text Analysis**:

- Complete sentences
- Natural language
- Avoid excessive punctuation

### Configuration Examples

**High Accuracy (Slow)**

```yaml
facial:
  confidence_threshold: 0.7
fusion:
  smoothing_window: 10
```

**Fast Processing (Less Accurate)**

```yaml
facial:
  confidence_threshold: 0.3
  frame_rate: 15
fusion:
  smoothing_window: 2
```

**Facial-Focused**

```yaml
fusion:
  weights:
    facial: 0.7
    audio: 0.2
    text: 0.1
```

## Advanced Usage

### Running Tests

```bash
# Run validation
python validate_setup.py

# Run specific model
python -m src.models.facial_emotion
```

### Custom Model Training

1. Prepare dataset
2. Modify trainer in respective model file
3. Save weights to `data/trained_models/`
4. Update config to use custom model

### Batch Processing

```python
from src.models.facial_emotion import FacialEmotionRecognizer
import cv2

recognizer = FacialEmotionRecognizer()

# Process video
cap = cv2.VideoCapture('video.mp4')
while True:
    ret, frame = cap.read()
    if not ret:
        break
    result = recognizer.predict(frame)
    print(result)
```

## Performance Optimization

| Setting                | Impact                     | Default |
| ---------------------- | -------------------------- | ------- |
| `frame_rate`           | Lower = faster             | 30 FPS  |
| `batch_size`           | Higher = faster (more RAM) | 32      |
| `confidence_threshold` | Higher = fewer results     | 0.5     |
| `smoothing_window`     | Larger = more stable       | 5       |
| Use GPU                | ~5-10x faster              | false   |

## Uninstallation

```bash
# Remove virtual environment
rmdir /s venv  # Windows
rm -rf venv    # macOS/Linux

# Or simply delete project folder
```

## Support & Documentation

- **README.md**: Full feature documentation
- **QUICKSTART.md**: Quick setup guide
- **configs/config.yaml**: Configuration options
- **logs/**: Application logs for debugging
- **src/models/**: Model implementations and comments

## Next Steps

1. ✅ Follow setup steps above
2. ✅ Run `python src/main.py`
3. ✅ Click "Start" to begin
4. ✅ Explore configuration options
5. ✅ Review statistics and results

---

**Issues?** Check `logs/emotion_recognition_*.log` for detailed error messages.
