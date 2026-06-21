import yaml
from ultralytics import YOLO
from pathlib import Path
import csv
import shutil

from config import MODEL_PATH, FEEDBACK_DIR, IMAGES_DIR, DATA_YAML, CLASS_NAMES


def write_data_yaml():
    config = {
        "path": str(FEEDBACK_DIR.resolve()),
        "train": "images",
        "val": "images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }

    DATA_YAML.write_text(
        yaml.dump(config, default_flow_style=False)
    )

    print(f"data.yaml written: {DATA_YAML}", flush=True)


def retrain(
    base_model_path: str = MODEL_PATH,
    epochs: int = 20,
    imgsz: int = 640,
    lr: float = 0.0005,
):
    """
    Fine-tune on corrected feedback dataset.
    """

    n_images = len(list(IMAGES_DIR.glob("*.*")))

    if n_images == 0:
        print(
            "\nFeedback dataset is empty. Collect feedback first.",
            flush=True
        )
        return None

    write_data_yaml()

    print(f"\nFine-tuning on {n_images} corrected image(s).", flush=True)
    print(f"Base model: {base_model_path}", flush=True)
    print(f"Epochs: {epochs} | lr: {lr}", flush=True)
    print("-" * 50, flush=True)

    model = YOLO(base_model_path)
    project_dir = Path("runs/detect").resolve()
    run_dir = project_dir / "food_model_finetuned"
    results_csv = run_dir / "results.csv"

    if results_csv.exists():

        results_csv.unlink()

    model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        lr0=lr,
        lrf=lr * 0.1,
        batch=min(4, max(1, n_images)),
        project=str(project_dir),
        name="food_model_finetuned",
        exist_ok=True,
        verbose=True,
    )

    expected_weights = (
        run_dir
        / "weights"
        / "best.pt"
    )

    candidates = sorted(
        project_dir.glob("**/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    if expected_weights.exists():

        new_weights = expected_weights

    elif candidates:

        new_weights = candidates[0]

    else:

        raise FileNotFoundError(
            f"No best.pt was created under {project_dir}"
        )

    final_weights = Path(base_model_path).resolve()
    visible_run_weights = project_dir / "latest_best.pt"

    shutil.copy2(
        new_weights,
        final_weights
    )

    if visible_run_weights.resolve() != final_weights:

        shutil.copy2(
            new_weights,
            visible_run_weights
        )

    metrics = read_training_metrics(results_csv)

    print(f"\nFine-tuned model saved: {new_weights}", flush=True)
    print(f"Application model overwritten: {final_weights}", flush=True)
    print(f"Visible run copy updated: {visible_run_weights}", flush=True)

    for weight_path in project_dir.glob("**/weights/*.pt"):

        if weight_path.resolve() != final_weights:

            weight_path.unlink(missing_ok=True)

    print("Temporary training weight files cleaned up.", flush=True)

    return {
        "weights": str(final_weights),
        "training_weights": str(visible_run_weights),
        "metrics": metrics,
    }


def read_training_metrics(results_csv):

    if not Path(results_csv).exists():

        return {}

    with Path(results_csv).open(newline="") as csv_file:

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
