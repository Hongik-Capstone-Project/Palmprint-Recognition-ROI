# Palm ROI Extractor

Extract normalized palm line regions from hand images using MediaPipe hand landmarks.

## Features

- **MediaPipe-based**: Detects 21 hand landmarks for accurate palm region extraction
- **Automatic rotation**: Aligns palm region based on hand orientation
- **Flexible output**: Grayscale or RGB, customizable size
- **Batch processing**: Process entire datasets efficiently
- **Quality validation**: Rejects low-quality extractions automatically

## Installation

```bash
pip install opencv-python mediapipe numpy
```

## Usage

### Single Image Extraction

**Display with visualization:**
```bash
python ROI.py image.jpg
```

**Save extracted ROI:**
```bash
python ROI.py image.jpg --output roi.png
```

**Custom options:**
```bash
python ROI.py image.jpg --output roi.png --output-size 256 --color --confidence 0.2
```

### Batch Dataset Processing

Process all images in a dataset:
```bash
python ROI.py --dataset dataset_split.json --output-dir ./ROI_output
```

With visualizations and custom split:
```bash
python ROI.py --dataset dataset_split.json --output-dir ./ROI_output \
              --output-size 256 --save-vis --split train
```

## Command Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `image` | - | Input image path (for single image mode) |
| `--output` | - | Output image path (saves file instead of displaying) |
| `--dataset` | - | Path to `dataset_split.json` for batch processing |
| `--output-dir` | `ROI_output` | Output directory for batch results |
| `--output-size` | `128` | Side length of output square (pixels) |
| `--split` | `all` | Process only `train` or `test` split |
| `--save-vis` | `false` | Save side-by-side visualizations during batch processing |
| `--confidence` | `0.3` | MediaPipe detection confidence threshold (0-1) |
| `--color` | `false` | Output RGB instead of grayscale |

## Python API

Use directly in your code:

```python
from ROI import PalmROIExtractor
import cv2

# Create extractor
extractor = PalmROIExtractor(
    output_size=128,      # Square output size
    grayscale=True,       # Grayscale or RGB
    min_detection_confidence=0.3  # Lower = more permissive
)

# Extract from file
roi = extractor.extract_from_path("image.jpg")
if roi is not None:
    cv2.imwrite("roi.png", roi)
else:
    print("Extraction failed")

# Extract from numpy array (BGR format)
img = cv2.imread("image.jpg")
roi = extractor.extract(img)
```

## Output Structure

### Single Image
- Direct `.png` file output

### Batch Processing
```
output_dir/
├── train/
│   ├── 0001/
│   │   ├── session1/
│   │   │   ├── 00001.png
│   │   │   └── ...
│   │   └── session2/
│   └── ...
├── test/
│   └── ...
└── vis/  (if --save-vis)
    ├── train/
    └── test/
```

## How It Works

1. **Hand Detection**: MediaPipe detects 21 hand landmarks
2. **Region Calculation**: Uses finger base landmarks (MCP joints) and wrist
3. **Rotation Correction**: Aligns palm based on hand orientation
4. **Cropping**: Extracts tight square containing all major palm lines
5. **Quality Check**: Rejects ROIs with too much background

## Tips

- **Low detection rate?** Decrease `--confidence` (e.g., `0.2`)
- **Want larger ROI?** Increase `--output-size` (e.g., `256`)
- **Dataset images dark?** Lower confidence threshold helps
- **Keep original colors?** Use `--color` flag

## Dataset Format

Expected `dataset_split.json` structure:
```json
{
  "persons": [
    {
      "person_id": 1,
      "split": "train",
      "session1": ["img_001.jpg", "img_002.jpg"],
      "session2": ["img_003.jpg", "img_004.jpg"]
    }
  ]
}
```

Images should be located in:
- `Dataset/session1/{filename}`
- `Dataset/session2/{filename}`
