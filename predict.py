# from ultralytics import YOLO
# from config import MODEL_PATH, CLASS_NAMES, thresholds


# def predict(image_path: str, model: YOLO) -> list:
#     """
#     Run prediction and return ONE best box per class
#     (highest confidence), tagged with above_threshold flag.
#     """
#     results = model.predict(image_path, conf=0.01, iou=0.3, verbose=False)

#     # Collect all raw boxes
#     raw = []
#     for result in results:
#         img_h, img_w = result.orig_shape
#         for box in result.boxes:
#             cls_id   = int(box.cls)
#             cls_name = model.names[cls_id]
#             conf     = float(box.conf)
#             x1, y1, x2, y2 = box.xyxy[0].tolist()
#             cx = ((x1 + x2) / 2) / img_w
#             cy = ((y1 + y2) / 2) / img_h
#             bw = (x2 - x1) / img_w
#             bh = (y2 - y1) / img_h
#             raw.append({
#                 "cls_id":   cls_id,
#                 "cls_name": cls_name,
#                 "conf":     conf,
#                 "yolo_box": [round(cx,6), round(cy,6), round(bw,6), round(bh,6)],
#             })

#     # Keep only highest confidence box per class
#     best_per_class = {}
#     for det in raw:
#         cls = det["cls_name"]
#         if cls not in best_per_class or det["conf"] > best_per_class[cls]["conf"]:
#             best_per_class[cls] = det

#     # Apply threshold and assign index
#     print("\n--- Best Box Per Class (all) ---")
#     final_detections = []
#     for idx, (cls_name, det) in enumerate(best_per_class.items()):
#         above = det["conf"] >= thresholds.get(cls_name, 0.25)
#         det["idx"]             = idx
#         det["above_threshold"] = above
#         final_detections.append(det)
#         status = "✓ above threshold" if above else "✗ below threshold"
#         print(f"  [{idx}] {cls_name}: {det['conf']:.2%}  — {status}")

#     filtered = [d for d in final_detections if d["above_threshold"]]
#     print("\n--- Detection Results (above threshold only) ---")
#     for d in filtered:
#         print(f"  ✓ {d['cls_name']}: {d['conf']:.0%}")
#     print(f"\n  Classes detected: {len(filtered)}")

#     return final_detections
from ultralytics import YOLO
from pathlib import Path
import cv2

from config import MODEL_PATH, CLASS_NAMES, thresholds


def predict(image_path: str, model: YOLO) -> list:
    """
    Run prediction and return ONE best box per class
    (highest confidence), tagged with above_threshold flag.
    Also saves prediction image for Flask UI.
    """

    image_file = Path(image_path).resolve()

    if not image_file.exists() or cv2.imread(str(image_file)) is None:

        raise ValueError(
            "The selected file could not be read as an image."
        )

    results = model.predict(
        str(image_file),
        conf=0.01,
        iou=0.3,
        save=False,
        verbose=False
    )

    output_dir = Path("static/results/prediction")

    output_dir.mkdir(parents=True, exist_ok=True)

    for result in results:

        plotted = result.plot()

        output_path = output_dir / image_file.name

        cv2.imwrite(str(output_path), plotted)

    # Collect all raw boxes
    raw = []

    for result in results:

        img_h, img_w = result.orig_shape

        for box in result.boxes:

            cls_id = int(box.cls)

            cls_name = model.names[cls_id]

            conf = float(box.conf)

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Convert to YOLO format
            cx = ((x1 + x2) / 2) / img_w
            cy = ((y1 + y2) / 2) / img_h

            bw = (x2 - x1) / img_w
            bh = (y2 - y1) / img_h

            raw.append({

                "cls_id": cls_id,

                "cls_name": cls_name,

                "conf": conf,

                "box_xyxy": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2)
                ],

                "yolo_box": [
                    round(cx, 6),
                    round(cy, 6),
                    round(bw, 6),
                    round(bh, 6)
                ],
            })

    # Keep highest confidence box per class
    best_per_class = {}

    for det in raw:

        cls = det["cls_name"]

        if (
            cls not in best_per_class
            or det["conf"] > best_per_class[cls]["conf"]
        ):

            best_per_class[cls] = det

    print("\n--- Best Box Per Class (all) ---")

    final_detections = []

    for idx, (cls_name, det) in enumerate(best_per_class.items()):

        above = det["conf"] >= thresholds.get(
            cls_name,
            0.25
        )

        det["idx"] = idx

        det["above_threshold"] = above

        final_detections.append(det)

        status = (
            "✓ above threshold"
            if above
            else "✗ below threshold"
        )

        print(
            f"  [{idx}] {cls_name}: "
            f"{det['conf']:.2%}  — {status}"
        )

    # Filter above threshold
    filtered = [
        d for d in final_detections
        if d["above_threshold"]
    ]

    print("\n--- Detection Results (above threshold only) ---")

    for d in filtered:

        print(
            f"  ✓ {d['cls_name']}: "
            f"{d['conf']:.0%}"
        )

    print(f"\n  Classes detected: {len(filtered)}")

    return final_detections
