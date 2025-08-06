# Yolo Computer vision 

![](icon/icon.gif)

This project aims to use an object detection deep learning model with tracking, using YOLOv8x with the Norfair library for real-time object detection and tracking in YouTube video streams.

## 📁 Project Structure

```
YOLOV8X-PYTO/
├── .pycache/           # Python cache files
├── .history            # History files
├── icon               # Project icons
├── .gitignore         # Git ignore rules
├── detector.py        # Main detection script
├── main.py           # Application entry point
├── README.md         # This file
├── requirements.txt  # Python dependencies
├── testing.mp4       # Test video file
└── yolov8x.pt       # YOLOv8 model file (REQUIRED)
```

## 🚀 Get Started

### Prerequisites
Ensure that your **Python** version is >= 3.9

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Download the YOLOv8 Model

You need to download the `yolov8x.pt` file. Choose one of the following methods:

#### Method 1: Direct Download (Recommended)
```bash
# Download YOLOv8x model (most accurate, ~136MB)
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt

# Or use curl
curl -L https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt -o yolov8x.pt
```

#### Method 2: Using Python (Automatic)
```python
from ultralytics import YOLO

# This will automatically download the model
model = YOLO('yolov8x.pt')
```

### Step 3: Run the Application

To make the inference, run the following command:

```bash
python main.py
```

## 🎯 Available YOLOv8 Models

Choose the model that best fits your needs:

| Model | Size | mAP | Speed | Use Case |
|-------|------|-----|-------|----------|
| `yolov8n.pt` | 6MB | 37.3 | Fastest | Mobile/Edge devices |
| `yolov8s.pt` | 22MB | 44.9 | Fast | Real-time applications |
| `yolov8m.pt` | 52MB | 50.2 | Balanced | General purpose |
| `yolov8l.pt` | 88MB | 52.9 | Slower | High accuracy needed |
| `yolov8x.pt` | 136MB | 53.9 | Slowest | Maximum accuracy |

**This project uses `yolov8x.pt` for maximum detection accuracy combined with Norfair for object tracking.**

## 📋 Model Download Links

```bash
# YOLOv8 Nano (fastest)
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# YOLOv8 Small
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt

# YOLOv8 Medium
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt

# YOLOv8 Large
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8l.pt

# YOLOv8 Extra Large (recommended for this project)
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt
```

## ⚠️ Important Notes

- **File Size**: The `yolov8x.pt` file is approximately 136MB
- **Internet Required**: First-time model loading may require internet connection
- **GPU Recommended**: For better performance, use a CUDA-compatible GPU
- **Python Version**: Requires Python 3.8 or higher

## 🔧 Troubleshooting

### Model File Not Found
```
FileNotFoundError: yolov8x.pt not found
```
**Solution**: Download the model file using the methods above and place it in the project root directory.

### Download Failed
```
urllib.error.URLError: <urlopen error>
```
**Solution**: Check your internet connection and try downloading manually from the browser.

### Memory Issues
If you encounter memory errors with `yolov8x.pt`:
1. Try a smaller model like `yolov8l.pt` or `yolov8m.pt`
2. Update the model filename in your code
3. Ensure you have at least 2GB of available RAM

## 📦 Alternative Installation

If you prefer to let the code handle model downloading automatically, ensure your `detector.py` or `main.py` includes:

```python
from ultralytics import YOLO

# This will download the model if it doesn't exist
model = YOLO('yolov8x.pt')
```

## 🆘 Need Help?

1. **Check file existence**: Verify `yolov8x.pt` is in the project root
2. **Verify file size**: The file should be approximately 136MB
3. **Check permissions**: Ensure you have read permissions for the model file
4. **Update dependencies**: Run `pip install --upgrade ultralytics`

## 📄 License

This project uses YOLOv8 models which are subject to the [AGPL-3.0 license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).

---

**Happy Object Detection! 🎯**