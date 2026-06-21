from pathlib import Path

MODEL_PATH   = "runs/detect/latest_best.pt"
FEEDBACK_DIR = Path("feedback_dataset")
IMAGES_DIR   = FEEDBACK_DIR / "images"
LABELS_DIR   = FEEDBACK_DIR / "labels"
DATA_YAML    = FEEDBACK_DIR / "data.yaml"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "chapati", "chutney", "curry", "daal", "dosa",
    "egg", "idli", "mix_veg", "rice", "sabudana_khichdi", "vada_pav"
]
NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

thresholds = {
    "chapati": 0.12, "chutney": 0.08, "curry": 0.10,
    "daal": 0.08,    "dosa": 0.8,    "egg": 0.35,
    "idli": 0.35,    "mix_veg": 0.08, "rice": 0.15,
    "sabudana_khichdi": 0.20, "vada_pav": 0.20
}
