# import shutil
# from pathlib import Path
# import cv2

# from config import CLASS_NAMES, NAME_TO_ID, IMAGES_DIR, LABELS_DIR
# from box_picker import pick_box


# def collect_feedback(detections: list, image_path: str) -> list:
#     """
#     Ask user to review detections visually with bounding boxes.
#     Returns corrected detections ready for saving.
#     """

#     above = [d for d in detections if d["above_threshold"]]

#     if not above:
#         print("\nNo detections above threshold — nothing to review.")
#         return []

#     print("\n─────────────────────────────────────────")
#     print("  FEEDBACK")
#     print("  y            → correct, keep it")
#     print("  n            → false positive, discard")
#     print("  <class name> → wrong label, fix it")
#     print(f"  Classes: {', '.join(CLASS_NAMES)}")
#     print("─────────────────────────────────────────")

#     corrected = []

#     image = cv2.imread(image_path)

#     if image is None:
#         print("Could not open image.")
#         return []

#     # Review detected objects visually
#     for d in above:

#         img = image.copy()

#         h, w = img.shape[:2]

#         cx, cy, bw, bh = d["yolo_box"]

#         # Convert YOLO coords → pixel coords
#         x1 = int((cx - bw / 2) * w)
#         y1 = int((cy - bh / 2) * h)

#         x2 = int((cx + bw / 2) * w)
#         y2 = int((cy + bh / 2) * h)

#         # Draw bounding box
#         cv2.rectangle(
#             img,
#             (x1, y1),
#             (x2, y2),
#             (0, 255, 0),
#             2
#         )

#         # Draw label
#         label = f"{d['cls_name']} {d['conf']:.0%}"

#         cv2.putText(
#             img,
#             label,
#             (x1, max(y1 - 10, 20)),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.7,
#             (0, 255, 0),
#             2
#         )

#         cv2.imshow("Detection Review", img)

#         cv2.waitKey(1)

#         while True:

#             ans = input(
#                 f"\n  [{d['idx']}] {d['cls_name']} ({d['conf']:.0%}) → "
#             ).strip().lower()

#             # Correct prediction
#             if ans == "y":

#                 corrected.append(d)

#                 print("       ✓ kept")

#                 break

#             # False positive
#             elif ans == "n":

#                 print("       ✗ discarded")

#                 break

#             # Wrong label → relabel
#             elif ans in NAME_TO_ID:

#                 fixed = dict(d)

#                 fixed["cls_id"] = NAME_TO_ID[ans]
#                 fixed["cls_name"] = ans

#                 corrected.append(fixed)

#                 print(f"       ↔ relabelled → {ans}")

#                 break

#             else:

#                 print("       ⚠ Type y / n / valid class name")

#     cv2.destroyAllWindows()

#     # Missed objects
#     print("\n─────────────────────────────────────────")
#     print("  Any objects the model MISSED?")
#     print("  Press Enter without typing anything to finish.")
#     print("─────────────────────────────────────────")

#     while True:

#         miss = input("\n  missed class: ").strip().lower()

#         if not miss:
#             break

#         if miss not in NAME_TO_ID:

#             print(f"  ⚠ Unknown class. Choose from: {CLASS_NAMES}")

#             continue

#         print(f"\n  Draw box for: {miss}")

#         # OpenCV box picker
#         box = pick_box(image_path)

#         corrected.append({
#             "cls_id": NAME_TO_ID[miss],
#             "cls_name": miss,
#             "conf": 1.0,
#             "yolo_box": box,
#         })

#         print(f"  ✓ Missed '{miss}' added")

#     return corrected


# def save_to_feedback_dataset(image_path: str, corrected_detections: list):
#     """
#     Save corrected image + YOLO labels
#     """

#     if not corrected_detections:
#         print("\nNothing to save.")
#         return

#     src = Path(image_path)

#     dst_img = IMAGES_DIR / src.name
#     dst_label = LABELS_DIR / f"{src.stem}.txt"

#     # Prevent overwrite
#     counter = 1

#     while dst_img.exists():

#         dst_img = IMAGES_DIR / f"{src.stem}_{counter}{src.suffix}"
#         dst_label = LABELS_DIR / f"{src.stem}_{counter}.txt"

#         counter += 1

#     # Copy image
#     shutil.copy2(src, dst_img)

#     # Save YOLO labels
#     lines = []

#     for d in corrected_detections:

#         cx, cy, bw, bh = d["yolo_box"]

#         lines.append(
#             f"{d['cls_id']} {cx} {cy} {bw} {bh}"
#         )

#     dst_label.write_text("\n".join(lines))

#     print("\n✓ Feedback saved")
#     print(f"  Image : {dst_img}")
#     print(f"  Label : {dst_label}")

#     total = len(list(IMAGES_DIR.glob("*.*")))

#     print(f"\n  Total feedback images: {total}")
import shutil
from pathlib import Path
import cv2

from config import CLASS_NAMES, NAME_TO_ID, IMAGES_DIR, LABELS_DIR
from box_picker import pick_box


def collect_feedback(detections: list, image_path: str) -> list:
    """
    Collect feedback for detections.
    Automatically keeps above-threshold detections.
    """

    above = [
        d for d in detections
        if d["above_threshold"]
    ]

    if not above:

        print("\nNo detections above threshold.")

        return []

    print("\n─────────────────────────────────────────")
    print("  AUTO FEEDBACK SYSTEM")
    print("  Keeping all above-threshold detections")
    print("─────────────────────────────────────────")

    corrected = []

    image = cv2.imread(image_path)

    if image is None:

        print("Could not open image.")

        return []

    # Automatically keep detections
    for d in above:

        corrected.append(d)

        print(
            f"✓ Kept: {d['cls_name']} "
            f"({d['conf']:.0%})"
        )

    # Optional missed object addition
    print("\n─────────────────────────────────────────")
    print(" Add missed food items manually")
    print(" Press Enter to skip")
    print("─────────────────────────────────────────")

    while True:

        miss = input("\nMissed class: ").strip().lower()

        # Stop adding
        if not miss:
            break

        # Invalid class
        if miss not in NAME_TO_ID:

            print(
                f"⚠ Invalid class. "
                f"Choose from: {CLASS_NAMES}"
            )

            continue

        print(f"\nDraw bounding box for: {miss}")

        # OpenCV box picker
        box = pick_box(image_path)

        corrected.append({

            "cls_id": NAME_TO_ID[miss],

            "cls_name": miss,

            "conf": 1.0,

            "above_threshold": True,

            "yolo_box": box,
        })

        print(f"✓ Added missed item: {miss}")

    return corrected


def save_to_feedback_dataset(
    image_path: str,
    corrected_detections: list
):
    """
    Save corrected image and YOLO labels
    into feedback dataset.
    """

    if not corrected_detections:

        print("\nNothing to save.")

        return

    src = Path(image_path)

    dst_img = IMAGES_DIR / src.name

    dst_label = LABELS_DIR / f"{src.stem}.txt"

    # Prevent overwrite
    counter = 1

    while dst_img.exists():

        dst_img = (
            IMAGES_DIR
            / f"{src.stem}_{counter}{src.suffix}"
        )

        dst_label = (
            LABELS_DIR
            / f"{src.stem}_{counter}.txt"
        )

        counter += 1

    # Copy image
    shutil.copy2(
        src,
        dst_img
    )

    # Create YOLO label lines
    lines = []

    for d in corrected_detections:

        cx, cy, bw, bh = d["yolo_box"]

        lines.append(
            f"{d['cls_id']} "
            f"{cx} {cy} {bw} {bh}"
        )

    # Save labels
    dst_label.write_text(
        "\n".join(lines)
    )

    print("\n✓ Feedback dataset saved")

    print(f"Image : {dst_img}")

    print(f"Label : {dst_label}")

    total = len(
        list(IMAGES_DIR.glob("*.*"))
    )

    print(f"\nTotal feedback images: {total}")