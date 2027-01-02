import sys
import os
import re
import random
import shutil
import logging
import multiprocessing
import yaml
import torch
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QGridLayout, QLabel, QComboBox, QLineEdit, QPushButton,
                             QProgressBar, QPlainTextEdit, QFileDialog, QSpinBox, QDoubleSpinBox, QFrame,
                             QScrollArea, QMessageBox)
from PyQt6.QtCore import Qt, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from ultralytics import YOLO

# Sizes that actually exist: {version: {task: sizes}}
MODELS = {
    "YOLO26": {"Detection": "nsmlx", "Segmentation": "nsmlx"},
    "YOLO11": {"Detection": "nsmlx", "Segmentation": "nsmlx"},
    "YOLOv10": {"Detection": "nsmblx"},
    "YOLOv9": {"Detection": "tsmce", "Segmentation": "ce"},
    "YOLOv8": {"Detection": "nsmlx", "Segmentation": "nsmlx"},
}

STYLE = """
QWidget { background: #0f1117; color: #e6e8ee; font-family: 'Segoe UI'; font-size: 10pt; }
QLabel { background: transparent; }
QFrame#card { background: #181b24; border: 1px solid #262b38; border-radius: 12px; }
QLabel#title { font-size: 19pt; font-weight: 700; }
QLabel#muted { color: #8b93a7; }
QLabel#section { color: #8b93a7; font-size: 9pt; font-weight: 700; }
QLabel#value { font-size: 18pt; font-weight: 700; color: #a5b4fc; }
QLabel#badge { border-radius: 11px; padding: 4px 12px; font-weight: 600; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #10131b; border: 1px solid #2d3343;
    border-radius: 7px; padding: 6px 8px; min-height: 20px; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border: 1px solid #6366f1; }
QComboBox QAbstractItemView { background: #181b24; selection-background-color: #6366f1; }
QDoubleSpinBox:disabled { color: #596075; }
QPushButton { background: #262b38; border: none; border-radius: 8px; padding: 8px 14px; }
QPushButton:hover { background: #323849; }
QPushButton:disabled { background: #1d212c; color: #596075; }
QPushButton#primary { background: #6366f1; color: white; font-weight: 700; padding: 12px; }
QPushButton#primary:hover { background: #7578f5; }
QPushButton#primary:disabled { background: #2e3050; color: #777b99; }
QProgressBar { background: #10131b; border: none; border-radius: 5px; max-height: 10px; }
QProgressBar::chunk { background: #6366f1; border-radius: 5px; }
QPlainTextEdit { background: #0b0d12; color: #b7f7c9; border: 1px solid #262b38;
    border-radius: 8px; font-family: 'Consolas', 'Courier New'; font-size: 9pt; }
QScrollArea { border: none; }
"""


class LogForwarder(logging.Handler):
    """Forwards Ultralytics messages to the log box."""

    def __init__(self, signal):
        super().__init__()
        self.signal = signal

    def emit(self, record):
        self.signal.emit(re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()))


class TrainingThread(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    epoch_signal = pyqtSignal(int, int, dict)
    finished_signal = pyqtSignal(str, str)  # (save folder, error message)

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.stop_requested = False
        self.batch = 0
        self.epoch = 1

    def on_epoch_start(self, trainer):
        self.batch = 0

    def on_batch_end(self, trainer):
        self.batch += 1
        self.epoch = trainer.epoch + 1
        done = trainer.epoch + self.batch / len(trainer.train_loader)
        self.progress_signal.emit(min(1000, int(done / trainer.epochs * 1000)))
        if self.stop_requested:
            trainer.stop = True

    def on_epoch_end(self, trainer):
        # Own counter: trainer.epoch may already be advanced during the final validation
        self.epoch_signal.emit(self.epoch, trainer.epochs, dict(trainer.metrics))

    def run(self):
        handler = LogForwarder(self.log_signal)
        logger = logging.getLogger("ultralytics")
        logger.addHandler(handler)
        try:
            # The task is detected from the -seg suffix in the model name.
            model = YOLO(self.params.pop("model_path"))
            model.add_callback("on_train_epoch_start", self.on_epoch_start)
            model.add_callback("on_train_batch_end", self.on_batch_end)
            model.add_callback("on_fit_epoch_end", self.on_epoch_end)
            model.train(project=os.path.abspath("runs"), **self.params)
            self.finished_signal.emit(str(model.trainer.save_dir), "")
        except Exception as e:
            self.finished_signal.emit("", str(e))
        finally:
            logger.removeHandler(handler)


def card(title):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 16)
    layout.setSpacing(8)
    if title:
        label = QLabel(title)
        label.setObjectName("section")
        layout.addWidget(label)
    return frame, layout


def spin(low, high, value, step=1):
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setSingleStep(step)
    return box


def form(layout, rows):
    grid = QGridLayout()
    grid.setVerticalSpacing(8)
    grid.setColumnStretch(1, 1)
    for row, (text, widget) in enumerate(rows):
        grid.addWidget(QLabel(text), row, 0)
        grid.addWidget(widget, row, 1)
    layout.addLayout(grid)


class YOLOInterface(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Training Panel")
        self.resize(1150, 760)
        self.setMinimumSize(960, 600)
        self.worker = None
        self.save_dir = ""
        self.gpu_ok = torch.cuda.is_available()
        self.init_ui()

    # ---------- UI ----------
    def init_ui(self):
        root = QVBoxLayout()
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("YOLO Training Panel")
        title.setObjectName("title")
        subtitle = QLabel("Pick a dataset, set up the model, watch it train.")
        subtitle.setObjectName("muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch()
        badge = QLabel(f"● GPU ready: {torch.cuda.get_device_name(0)}" if self.gpu_ok
                       else "● No GPU found, using CPU")
        badge.setObjectName("badge")
        badge.setStyleSheet("background:#12351f; color:#4ade80;" if self.gpu_ok
                            else "background:#3a2c10; color:#fbbf24;")
        header.addWidget(badge, alignment=Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)

        # Left column: settings
        side = QWidget()
        left = QVBoxLayout(side)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(12)

        box, layout = card("1 · DATASET")
        path_row = QHBoxLayout()
        self.txt_path = QLineEdit()
        self.txt_path.setPlaceholderText("Folder with images and labels")
        browse = QPushButton("Browse")
        browse.clicked.connect(self.select_folder)
        path_row.addWidget(self.txt_path)
        path_row.addWidget(browse)
        layout.addLayout(path_row)
        split_row = QHBoxLayout()
        self.spin_train, self.spin_val, self.spin_test = spin(1, 99, 70), spin(1, 99, 20), spin(0, 98, 10)
        for text, widget in (("Train %", self.spin_train), ("Val %", self.spin_val),
                             ("Test %", self.spin_test)):
            column = QVBoxLayout()
            label = QLabel(text)
            label.setObjectName("muted")
            column.addWidget(label)
            column.addWidget(widget)
            split_row.addLayout(column)
        layout.addLayout(split_row)
        left.addWidget(box)

        box, layout = card("2 · MODEL")
        self.combo_ver, self.combo_task, self.combo_size = QComboBox(), QComboBox(), QComboBox()
        self.combo_ver.addItems(MODELS)
        self.combo_ver.currentTextChanged.connect(self.update_tasks)
        self.combo_task.currentTextChanged.connect(self.update_sizes)
        self.update_tasks()
        form(layout, [("Version", self.combo_ver), ("Task", self.combo_task),
                      ("Size", self.combo_size)])
        left.addWidget(box)

        box, layout = card("3 · TRAINING")
        self.combo_device = QComboBox()
        self.combo_device.addItem("GPU" if self.gpu_ok else "GPU (unavailable)", 0)
        self.combo_device.addItem("CPU", "cpu")
        self.combo_device.setCurrentIndex(0 if self.gpu_ok else 1)
        self.spin_epochs = spin(1, 1000, 100)
        self.spin_imgsz = spin(32, 2048, 640, 32)
        self.spin_batch = spin(0, 256, 16)
        self.spin_batch.setSpecialValueText("Auto")
        form(layout, [("Device", self.combo_device), ("Epoch", self.spin_epochs),
                      ("Image size", self.spin_imgsz), ("Batch", self.spin_batch)])
        left.addWidget(box)

        box, layout = card("4 · ADVANCED")
        self.spin_patience = spin(0, 1000, 50)
        self.spin_patience.setSpecialValueText("Off")
        self.spin_patience.setToolTip("Stop early if there is no improvement for this many epochs.")
        self.combo_optimizer = QComboBox()
        self.combo_optimizer.addItems(["auto", "SGD", "Adam", "AdamW"])
        self.spin_lr = QDoubleSpinBox()
        self.spin_lr.setDecimals(5)
        self.spin_lr.setRange(0.00001, 1.0)
        self.spin_lr.setSingleStep(0.001)
        self.spin_lr.setValue(0.01)
        self.spin_lr.setEnabled(False)
        self.spin_lr.setToolTip("Used only when the optimizer is not 'auto'.")
        self.combo_optimizer.currentTextChanged.connect(
            lambda name: self.spin_lr.setEnabled(name != "auto"))
        self.spin_workers = spin(0, 32, 8)
        self.spin_workers.setToolTip("Data loading processes. Lower this if you run out of memory.")
        form(layout, [("Patience", self.spin_patience), ("Optimizer", self.combo_optimizer),
                      ("Learning rate", self.spin_lr), ("Workers", self.spin_workers)])
        left.addWidget(box)
        left.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)
        body.addWidget(scroll)

        # Right column: monitoring
        right = QVBoxLayout()
        right.setSpacing(12)

        tiles = QHBoxLayout()
        self.values = {}
        for name in ("Epoch", "Precision", "Recall", "mAP50", "mAP50-95"):
            box, layout = card(name.upper())
            value = QLabel("—")
            value.setObjectName("value")
            layout.addWidget(value)
            self.values[name] = value
            tiles.addWidget(box)
        right.addLayout(tiles)

        box, layout = card("PROGRESS")
        self.status = QLabel("Ready")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        right.addWidget(box)

        box, layout = card("LOGS")
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumBlockCount(2000)
        layout.addWidget(self.log_output)
        right.addWidget(box, stretch=1)

        buttons = QHBoxLayout()
        self.btn_start = QPushButton("▶  Start Training")
        self.btn_start.setObjectName("primary")
        self.btn_start.clicked.connect(self.process_and_train)
        self.btn_stop = QPushButton("■  Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_training)
        self.btn_open = QPushButton("Open results folder")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.save_dir)))
        buttons.addWidget(self.btn_start, stretch=1)
        buttons.addWidget(self.btn_stop)
        buttons.addWidget(self.btn_open)
        right.addLayout(buttons)

        body.addLayout(right, stretch=1)
        root.addLayout(body, stretch=1)

        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

    def update_tasks(self):
        self.combo_task.clear()
        self.combo_task.addItems(MODELS[self.combo_ver.currentText()])

    def update_sizes(self, task):
        if task:
            self.combo_size.clear()
            self.combo_size.addItems(list(MODELS[self.combo_ver.currentText()][task]))

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select dataset")
        if folder:
            self.txt_path.setText(folder)

    def log(self, text):
        self.log_output.appendPlainText(text)

    # ---------- Dataset ----------
    def prepare_dataset(self, source_path):
        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        files = [f for f in os.listdir(source_path) if f.lower().endswith(extensions)]
        if len(files) < 2:
            raise ValueError("The folder must contain at least 2 images.")
        random.shuffle(files)

        train, val, test = self.spin_train.value(), self.spin_val.value(), self.spin_test.value()
        if train + val + test != 100:
            raise ValueError("Train, Val and Test must add up to 100.")
        v_count = max(1, int(len(files) * val / 100))
        t_count = min(len(files) - v_count, max(1, int(len(files) * train / 100)))
        splits = {'train': files[:t_count], 'val': files[t_count:t_count + v_count],
                  'test': files[t_count + v_count:]}

        root = os.path.join(source_path, "yolo_ready_data")
        for split, names in splits.items():
            # Remove the previous split so old images don't leak into the new one
            shutil.rmtree(os.path.join(root, split), ignore_errors=True)
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(root, split, sub), exist_ok=True)
            for f in names:
                shutil.copy(os.path.join(source_path, f), os.path.join(root, split, "images", f))
                label = os.path.splitext(f)[0] + ".txt"
                if os.path.exists(os.path.join(source_path, label)):
                    shutil.copy(os.path.join(source_path, label),
                                os.path.join(root, split, "labels", label))

        classes = []
        classes_path = os.path.join(source_path, "classes.txt")
        if os.path.exists(classes_path):
            with open(classes_path, "r", encoding="utf-8-sig") as f:
                for line in filter(None, map(str.strip, f)):
                    # Drop the leading index in lines such as "0 person"
                    parts = line.split(maxsplit=1)
                    classes.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)

        config = {'path': os.path.abspath(root), 'train': 'train/images', 'val': 'val/images',
                  'names': dict(enumerate(classes or ["object"]))}
        if splits['test']:
            config['test'] = 'test/images'
        yaml_path = os.path.join(root, "config.yaml")
        with open(yaml_path, 'w', encoding="utf-8") as f:
            yaml.dump(config, f, allow_unicode=True)
        self.log(f"Dataset ready: {', '.join(f'{k} {len(v)}' for k, v in splits.items())}")
        return yaml_path

    # ---------- Training ----------
    def process_and_train(self):
        source = self.txt_path.text()
        if not os.path.isdir(source):
            QMessageBox.warning(self, "Dataset", "Please select a valid dataset folder.")
            return
        device = self.combo_device.currentData()
        if device != "cpu" and not self.gpu_ok:
            QMessageBox.information(
                self, "GPU unavailable",
                "GPU training needs an NVIDIA graphics card and a CUDA build of PyTorch.\n\n"
                "The downloaded .exe supports CPU only. For GPU, download the source code from "
                "GitHub and run run_gpu.bat.")
            return
        try:
            data = self.prepare_dataset(source)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Dataset", str(e))
            return

        suffix = "-seg" if self.combo_task.currentText() == "Segmentation" else ""
        # e.g. yolo26 + n + -seg + .pt (downloaded automatically if missing)
        name = f"{self.combo_ver.currentText().lower()}{self.combo_size.currentText()}{suffix}.pt"

        for value in self.values.values():
            value.setText("—")
        self.progress.setValue(0)
        self.status.setText(f"{name} is being prepared…")
        self.set_running(True)

        self.worker = TrainingThread({
            'model_path': name, 'data': data, 'device': device,
            'epochs': self.spin_epochs.value(), 'imgsz': self.spin_imgsz.value(),
            'batch': self.spin_batch.value() or -1,
            'patience': self.spin_patience.value(), 'workers': self.spin_workers.value(),
            'optimizer': self.combo_optimizer.currentText(),
            **({'lr0': self.spin_lr.value()} if self.spin_lr.isEnabled() else {}),
        })
        self.worker.log_signal.connect(self.log)
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.epoch_signal.connect(self.on_epoch)
        self.worker.finished_signal.connect(self.training_finished)
        self.worker.start()

    def set_running(self, running):
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        if running:
            self.btn_open.setEnabled(False)

    def stop_training(self):
        self.worker.stop_requested = True
        self.btn_stop.setEnabled(False)
        self.status.setText("Stopping, saving the last results…")

    def on_progress(self, value):
        self.progress.setValue(value)
        if not self.worker.stop_requested:
            self.status.setText(f"Training… {value // 10}%")

    def on_epoch(self, epoch, total, metrics):
        self.values["Epoch"].setText(f"{epoch}/{total}")
        # Mask (M) metrics for segmentation, box (B) metrics for detection
        kind = "M" if "metrics/mAP50(M)" in metrics else "B"
        for name, key in (("Precision", "precision"), ("Recall", "recall"),
                          ("mAP50", "mAP50"), ("mAP50-95", "mAP50-95")):
            value = metrics.get(f"metrics/{key}({kind})")
            if value is not None:
                self.values[name].setText(f"{value:.3f}")

    def training_finished(self, save_dir, error):
        stopped = self.worker.stop_requested
        self.set_running(False)
        if error:
            self.status.setText("Training failed")
            self.log(f"Training error: {error}")
            return
        self.save_dir = save_dir
        self.btn_open.setEnabled(True)
        if not stopped:
            self.progress.setValue(1000)
        self.status.setText("Training stopped" if stopped else "Training complete ✓")
        self.log(f"[DONE] Results: {save_dir}")

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Training in progress",
                                    "Stop the training and wait for it to finish before closing.")
            event.ignore()


if __name__ == "__main__":
    # Prevents training subprocesses from opening new windows in the .exe
    multiprocessing.freeze_support()
    # Save models and results next to the program when running as .exe
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = YOLOInterface()
    window.show()
    sys.exit(app.exec())
