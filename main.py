# from ultralytics import YOLO

# from config import MODEL_PATH, IMAGES_DIR
# from predict import predict
# from feedback import collect_feedback, save_to_feedback_dataset
# from retrain import retrain


# if __name__ == "__main__":

#     # Change image path here
#     IMAGE = "test_images/Indian-Chicken-Thali-Recipe2.jpg"

#     # Load model
#     model = YOLO(MODEL_PATH)

#     # Initial prediction
#     detections = predict(IMAGE, model)

#     # Collect feedback
#     corrected = collect_feedback(
#         detections,
#         IMAGE
#     )

#     # Save corrected labels
#     save_to_feedback_dataset(
#         IMAGE,
#         corrected
#     )

#     # Dataset size
#     print("\n─────────────────────────────────────────")

#     n = len(list(IMAGES_DIR.glob("*.*")))

#     print(f"Feedback dataset size: {n} image(s)")

#     if n < 5:
#         print("Tip: collect at least 10–20 images before retraining")

#     # Retrain option
#     do_train = input("\nRetrain now? (y/n): ").strip().lower()

#     if do_train == "y":

#         # Retrain model
#         new_path = retrain(
#             base_model_path=MODEL_PATH,
#             epochs=20,
#             lr=0.0005
#         )

#         # Load newly trained model
#         if new_path:

#             model = YOLO(new_path)

#             print("\n✅ Using NEW trained model")
#             print(new_path)

#             # Run prediction again using new model
#             print("\nRunning prediction again with trained model...\n")

#             detections = predict(
#                 IMAGE,
#                 model
#             )

#     else:

#         print("\nSkipped retraining.")
import site
import sys

user_site = site.getusersitepackages()

if user_site not in sys.path:

    sys.path.append(user_site)

from pathlib import Path
import json
import csv
import threading
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, url_for
from ultralytics import YOLO
import os
from werkzeug.utils import secure_filename

from config import MODEL_PATH, IMAGES_DIR, CLASS_NAMES, NAME_TO_ID
from predict import predict
from feedback import save_to_feedback_dataset
from retrain import retrain

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results/prediction"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)

if not Path(MODEL_PATH).exists() and Path("best.pt").exists():

    import shutil

    shutil.copy2(
        "best.pt",
        MODEL_PATH
    )

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = None
model_loaded_mtime = None
RETRAIN_EPOCHS = 5
TRAINING_STATUS = {
    "running": False,
    "state": "idle",
    "epoch": 0,
    "epochs": RETRAIN_EPOCHS,
    "message": "Ready",
    "metrics": {},
    "weights": MODEL_PATH,
    "run_weights": "",
}
TRAINING_LOCK = threading.Lock()


@app.after_request
def add_no_cache_headers(response):

    response.headers["Cache-Control"] = (
        "no-store, no-cache, must-revalidate, max-age=0"
    )
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response


def get_model_status():

    model_path = Path(MODEL_PATH)
    exists = model_path.exists()
    updated_at = None

    if exists:

        updated_at = datetime.fromtimestamp(
            model_path.stat().st_mtime
        ).strftime("%Y-%m-%d %H:%M:%S")

    return {
        "exists": exists,
        "path": MODEL_PATH,
        "updated_at": updated_at,
    }


def load_model():

    global model, model_loaded_mtime

    model_path = Path(MODEL_PATH)

    if not model_path.exists():

        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    current_mtime = model_path.stat().st_mtime

    if model is None or model_loaded_mtime != current_mtime:

        model = YOLO(MODEL_PATH)
        model_loaded_mtime = current_mtime

        print(
            f"Loaded model from {MODEL_PATH} "
            f"updated at {datetime.fromtimestamp(current_mtime)}",
            flush=True
        )

    return model


def get_training_results_csv():

    return (
        Path("runs/detect").resolve()
        / "food_model_finetuned"
        / "results.csv"
    )


def read_training_metrics():

    results_csv = get_training_results_csv()

    if not results_csv.exists():

        return {}

    with results_csv.open(newline="") as csv_file:

        rows = list(csv.DictReader(csv_file))

    if not rows:

        return {}

    last = rows[-1]

    def get_float(key):

        value = last.get(key)

        if value is None or value == "":

            return None

        return float(value)

    return {
        "epoch": int(float(last.get("epoch", 0))),
        "precision": get_float("metrics/precision(B)"),
        "recall": get_float("metrics/recall(B)"),
        "map50": get_float("metrics/mAP50(B)"),
        "map50_95": get_float("metrics/mAP50-95(B)"),
    }


def get_training_status():

    with TRAINING_LOCK:

        status = dict(TRAINING_STATUS)

    metrics = read_training_metrics()

    if metrics:

        status["metrics"] = metrics
        status["epoch"] = min(
            metrics.get("epoch", status["epoch"]),
            status["epochs"]
        )

        if status["running"]:

            status["message"] = (
                f"Training epoch {status['epoch']} of "
                f"{status['epochs']}"
            )

    return status


def set_training_status(**updates):

    with TRAINING_LOCK:

        TRAINING_STATUS.update(updates)


def get_upload_path(filename):

    upload_root = Path(app.config["UPLOAD_FOLDER"]).resolve()

    return upload_root / filename


def is_uploaded_file(path):

    try:

        Path(path).resolve().relative_to(
            Path(app.config["UPLOAD_FOLDER"]).resolve()
        )

        return True

    except ValueError:

        return False


def save_uploaded_image(file, filename):

    stem = Path(filename).stem or "upload"
    safe_name = f"{stem}.jpg"
    data = np.frombuffer(file.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:

        raise ValueError(
            "The selected file could not be read as an image."
        )

    filepath = get_upload_path(safe_name)

    cv2.imwrite(str(filepath), image)

    return safe_name, filepath


def render_home(**context):

    defaults = {
        "detections": None,
        "image_path": None,
        "result_image_path": None,
        "dataset_size": len(list(IMAGES_DIR.glob("*.*"))),
        "model_status": get_model_status(),
        "class_names": CLASS_NAMES,
        "retrain_epochs": RETRAIN_EPOCHS,
        "training_status": get_training_status(),
    }

    defaults.update(context)

    return render_template(
        "index.html",
        **defaults
    )


# HOME PAGE
@app.route("/")
def home():

    return render_home()


# DETECT FOOD
@app.route("/detect", methods=["POST"])
def detect():

    global model

    # Check image uploaded
    if "image" not in request.files:

        return render_home(
            error_message="Please choose an image before running detection."
        )

    file = request.files["image"]

    # Empty file check
    if file.filename == "":

        return render_home(
            error_message="Please choose an image before running detection."
        )

    if not Path(MODEL_PATH).exists():

        return render_home(
            error_message=f"Model weights not found: {MODEL_PATH}"
        )

    if get_training_status()["running"]:

        return render_home(
            error_message=(
                "Training is still running. Please wait until it finishes "
                "before running a new prediction."
            )
        )

    # Save uploaded image
    filename = secure_filename(file.filename)

    if not filename:

        return render_home(
            error_message="Please upload an image with a valid file name."
        )

    try:

        filename, filepath = save_uploaded_image(
            file,
            filename
        )

    except ValueError as exc:

        return render_home(
            error_message=str(exc)
        )

    # Run prediction
    try:

        active_model = load_model()

        detections = predict(
            str(filepath),
            active_model
        )

    except ValueError as exc:

        return render_home(
            error_message=str(exc)
        )

    dataset_size = len(list(IMAGES_DIR.glob("*.*")))

    result_path = Path(RESULT_FOLDER) / filename

    return render_home(
        detections=detections,
        image_path=url_for(
            "static",
            filename=f"uploads/{filename}"
        ),
        source_image_path=str(filepath),
        result_image_path=url_for(
            "static",
            filename=f"results/prediction/{filename}"
        ) if result_path.exists() else None,
        dataset_size=dataset_size
    )


@app.route("/feedback", methods=["POST"])
def save_feedback():

    image_path = request.form.get("image_path", "")
    feedback_payload = request.form.get("feedback_payload", "[]")

    if not image_path:

        return render_home(
            error_message="No image was provided for feedback."
        )

    source_path = Path(image_path)

    if not source_path.exists() or not is_uploaded_file(source_path):

        return render_home(
            error_message="Feedback image could not be found in uploads."
        )

    try:

        items = json.loads(feedback_payload)

    except json.JSONDecodeError:

        return render_home(
            error_message="Feedback data could not be read."
        )

    corrected = []

    for item in items:

        status = item.get("status")

        if status == "discard":

            continue

        cls_name = item.get("cls_name")
        yolo_box = item.get("yolo_box")

        if cls_name not in NAME_TO_ID or not isinstance(yolo_box, list):

            continue

        if len(yolo_box) != 4:

            continue

        corrected.append({
            "cls_id": NAME_TO_ID[cls_name],
            "cls_name": cls_name,
            "conf": float(item.get("conf", 1.0)),
            "above_threshold": True,
            "yolo_box": [
                round(float(value), 6)
                for value in yolo_box
            ],
        })

    if not corrected:

        return render_home(
            error_message="All detections were discarded. Nothing was saved."
        )

    save_to_feedback_dataset(
        str(source_path),
        corrected
    )

    return render_home(
        retrain_message=(
            f"Feedback saved with {len(corrected)} labelled "
            f"item{'s' if len(corrected) != 1 else ''}."
        )
    )


def run_retraining_job(feedback_count):

    global model, model_loaded_mtime

    try:

        set_training_status(
            running=True,
            state="running",
            epoch=0,
            epochs=RETRAIN_EPOCHS,
            message=(
                f"Training started for {RETRAIN_EPOCHS} epoch(s) "
                f"using {feedback_count} feedback image(s)."
            ),
            metrics={},
        )

        print(
            f"Starting retraining for {RETRAIN_EPOCHS} epoch(s) "
            f"using {feedback_count} feedback image(s).",
            flush=True
        )

        result = retrain(
            base_model_path=MODEL_PATH,
            epochs=RETRAIN_EPOCHS,
            lr=0.0005
        )

        if not result:

            set_training_status(
                running=False,
                state="error",
                message="Retraining finished, but no weights were returned."
            )

            return

        new_path = result["weights"]

        if not Path(new_path).exists():

            set_training_status(
                running=False,
                state="error",
                message=f"New weights file was not found: {new_path}"
            )

            return

        model = YOLO(new_path)
        model_loaded_mtime = Path(new_path).stat().st_mtime

        metrics = result.get("metrics") or read_training_metrics()

        set_training_status(
            running=False,
            state="done",
            epoch=RETRAIN_EPOCHS,
            metrics=metrics,
            weights=new_path,
            run_weights=result.get("training_weights", ""),
            message=(
                f"Training finished after {RETRAIN_EPOCHS} epoch(s). "
                f"Loaded updated model: {new_path}"
            )
        )

        print(
            f"Retraining finished after {RETRAIN_EPOCHS} epoch(s). "
            f"Loaded updated model: {new_path}",
            flush=True
        )

    except Exception as exc:

        set_training_status(
            running=False,
            state="error",
            message=f"Retraining failed: {exc}"
        )

        print(f"Retraining failed: {exc}", flush=True)


# RETRAIN MODEL
@app.route("/retrain", methods=["POST"])
def retrain_model():

    if not Path(MODEL_PATH).exists():

        return render_home(
            error_message=f"Base model weights not found: {MODEL_PATH}"
        )

    feedback_count = len(list(IMAGES_DIR.glob("*.*")))

    if feedback_count == 0:

        return render_home(
            error_message="Save feedback labels before retraining."
        )

    if get_training_status()["running"]:

        return render_home(
            retrain_message="Training is already running."
        )

    thread = threading.Thread(
        target=run_retraining_job,
        args=(feedback_count,),
        daemon=True
    )

    thread.start()

    return render_home(
        retrain_message=(
            f"Training started for {RETRAIN_EPOCHS} epoch(s). "
            "Progress will update below."
        )
    )


@app.route("/training-status")
def training_status():

    return jsonify(get_training_status())


if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )
