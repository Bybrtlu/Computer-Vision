**English** | [Türkçe](README.tr.md)

# YOLO Multi-Task Training Panel

A desktop application built with PyQt6 that lets you train Ultralytics YOLO models through a graphical interface.

![Application screenshot](screenshot.png)

[⬇️ Download for Windows](https://github.com/Bybrtlu/Computer-Vision/releases/latest/download/YOLOPanel-windows-cpu.zip)

Unzip the file and run `YOLOPanel.exe`. No Python installation is needed. This build trains on CPU only.

## 🚀 Features
- **Multiple versions:** YOLOv8, YOLOv9, YOLOv10, YOLO11 and YOLO26 (not every size and task exists for every version).
- **Tasks:** Object detection and segmentation.
- **Automatic dataset preparation:** Splits your images and labels into `Train / Val / Test` sets and creates the `yaml` config file.
- **Background training:** The interface stays responsive. Live epoch, precision, recall and mAP values, with a Stop button.

## ⚡ GPU training
You need an NVIDIA graphics card and Python 3.11-3.13 (added to PATH). Download the source with **Code → Download ZIP**, unzip it and run `run_gpu.bat`. The first start downloads several GB.

## ⚙️ Running from source
```bash
pip install ultralytics PyQt6 pyyaml
python cvtrainingproject.py
```

## 🖥️ Usage
1. Select the model version, size (n, s, m, l, x), task and device.
   Optional: patience, optimizer, learning rate and workers.
2. Set the epochs, image size and batch size.
3. Select the folder with your images and labels. It must also contain `classes.txt` (see the example in this repository).
4. Click **Start Training**.

## 📄 License
[AGPL-3.0](LICENSE)
