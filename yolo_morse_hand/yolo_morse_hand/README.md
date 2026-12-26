# Hand Morse AI — Independent YOLOv8 & ST-GCN Gesture Recognition

Centralized PySide6 desktop application that recognizes hand gestures from a webcam and decodes them into Morse code using **two strictly independent AI models**:

- **YOLOv8n** (Object Detection with Bounding Boxes — preserves existing trained weights at `runs/detect/hand_morse_model/weights/best.pt`)
- **ST-GCN** (Spatial-Temporal Graph Convolutional Network over 21 MediaPipe hand landmarks across `T` consecutive frames)

Only **one** model runs at a time. Both models feed the exact same shared `MorseEngine` and edge-triggered `GestureProcessor`.

## Morse Mapping (Identical for Both Models)
| Gesture | Action |
|---|---|
| `fist` | Dot (`.`) |
| `palm` | Dash (`-`) |
| `ok` | Confirm current Morse sequence, decode character, insert space |

## Quick Start
```bash
pip install -r requirements.txt
python main.py
```

### Collecting Landmark Data & Training ST-GCN
```bash
python -m training.collect_data
python -m training.train_stgcn
```

### Running Fair Benchmarks
```bash
python -m training.benchmark
```

For full beginner-friendly Vietnamese documentation explaining every module, parameter, ST-GCN math/architecture, GUI usage, optimization, and troubleshooting, see [README_VI.md](README_VI.md).
