# Food Detection

Food Detection is a Flask web app that uses a custom Ultralytics YOLOv11 model to detect Indian food items in uploaded images. The app can save user-corrected feedback in YOLO format and fine-tune the model again from the collected feedback dataset.

## Features

- Upload a food image from the browser.
- Detect food items with a YOLOv11 model.
- Save prediction images under `static/results/prediction`.
- Collect corrected labels into `feedback_dataset/images` and `feedback_dataset/labels`.
- Retrain the model from feedback data.
- Track retraining status from the web UI.

## Detected Classes

The model is configured for:

- chapati
- chutney
- curry
- daal
- dosa
- egg
- idli
- mix_veg
- rice
- sabudana_khichdi
- vada_pav

## Project Structure

```text
.
|-- main.py                 # Flask app and routes
|-- predict.py              # YOLO prediction logic
|-- feedback.py             # Feedback dataset saving
|-- retrain.py              # Model fine-tuning
|-- config.py               # Paths, classes, and thresholds
|-- box_picker.py           # OpenCV box selection helper
|-- best.pt                 # Original model weights
|-- runs/detect/latest_best.pt
|-- feedback_dataset/       # Corrected images and YOLO labels
|-- static/                 # CSS, JS, uploads, and prediction outputs
|-- templates/              # Flask templates
`-- test_images/            # Sample images for testing
```

## Requirements

- Python 3.10 or newer is recommended.
- A working `pip` installation.
- The model weights file `best.pt` or `runs/detect/latest_best.pt`.

For retraining, a machine with a GPU is recommended, but the app can run inference on CPU.

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run The App

Start the Flask application:

```powershell
python main.py
```

Then open the local URL printed in the terminal, usually:

```text
http://127.0.0.1:5000
```

## How To Use

1. Open the app in a browser.
2. Upload a food image.
3. Submit it for detection.
4. Review the detected food items and save feedback if corrections are needed.
5. Use retraining after enough corrected images have been collected.

## Model And Data Notes

- `config.py` sets the active model path to `runs/detect/latest_best.pt`.
- If `runs/detect/latest_best.pt` does not exist but `best.pt` does, `main.py` copies `best.pt` into the expected model path.
- Feedback images are stored in `feedback_dataset/images`.
- Feedback labels are stored in `feedback_dataset/labels`.
- `retrain.py` writes `feedback_dataset/data.yaml` before training.
- Fine-tuned weights are copied back to the active model path.

## Common Commands

Run prediction through the web app:

```powershell
python main.py
```

Check installed package versions:

```powershell
pip freeze
```

Install dependencies again after changes:

```powershell
pip install -r requirements.txt
```
