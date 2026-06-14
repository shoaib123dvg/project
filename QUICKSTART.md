# Quick Start Guide

## Setup (5 minutes)

### 1. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Application

```bash
python src/main.py
```

## First Run

1. **Grant Permissions**
   - Allow camera access when prompted
   - Allow microphone access when prompted

2. **Start Recognition**
   - Click **Start** button
   - Webcam feed will appear
   - Real-time emotion detection begins

3. **Adjust Settings**
   - Use sliders to adjust modality weights
   - Toggle modalities on/off as needed

4. **Test Features**
   - **Facial**: Smile, frown, look angry
   - **Audio**: Speak with different emotions
   - **Text**: Enter text for analysis

## Key Features

| Feature               | How to Use                                   |
| --------------------- | -------------------------------------------- |
| **Video Feed**        | Automatically captures and analyzes faces    |
| **Text Analysis**     | Type text in right panel and click "Analyze" |
| **Weight Adjustment** | Use sliders to change modality importance    |
| **Statistics**        | Click "Statistics" for performance metrics   |
| **Settings**          | Toggle modalities on/off with buttons        |

## Troubleshooting

| Issue                     | Solution                                                   |
| ------------------------- | ---------------------------------------------------------- |
| No camera detected        | Check permissions or try different camera device in config |
| Slow performance          | Disable unnecessary modalities or use GPU mode             |
| Model download fails      | Check internet connection or download manually             |
| Text analysis not working | Ensure transformers library is installed                   |

## Configuration

Quick config edits in `configs/config.yaml`:

```yaml
# Adjust emotion thresholds
facial:
  confidence_threshold: 0.5

# Change fusion weights
fusion:
  weights:
    facial: 0.4
    audio: 0.35
    text: 0.25
```

## Tips for Best Results

✅ **Good lighting** for facial recognition
✅ **Clear audio input** for audio emotion
✅ **Complete sentences** for text analysis
✅ **Stable camera position** for consistent results
✅ **Adjust weights** based on your use case

## Next Steps

- Explore `configs/config.yaml` for advanced settings
- Review `README.md` for detailed documentation
- Check `src/models/` for model customization
- Monitor `logs/` for application insights

---

**Need help?** See README.md or check logs/ directory for detailed error messages.
