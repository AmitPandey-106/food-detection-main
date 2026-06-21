import cv2


def pick_box(image_path: str):

    img = cv2.imread(image_path)

    if img is None:
        print("Could not open image")
        return [0.5, 0.5, 0.5, 0.5]

    clone = img.copy()

    drawing = False
    ix, iy = -1, -1
    fx, fy = -1, -1

    box_drawn = False

    def draw_box(event, x, y, flags, param):

        nonlocal ix, iy, fx, fy, drawing, img, clone, box_drawn

        # Mouse press
        if event == cv2.EVENT_LBUTTONDOWN:

            drawing = True
            ix, iy = x, y

        # Mouse move
        elif event == cv2.EVENT_MOUSEMOVE:

            if drawing:

                img = clone.copy()

                cv2.rectangle(img, (ix, iy), (x, y), (0, 255, 0), 2)

        # Mouse release
        elif event == cv2.EVENT_LBUTTONUP:

            drawing = False
            fx, fy = x, y

            img = clone.copy()

            cv2.rectangle(img, (ix, iy), (fx, fy), (0, 255, 0), 2)

            box_drawn = True


    window_name = "Draw Box"

    cv2.namedWindow(window_name)

    cv2.setMouseCallback(window_name, draw_box)

    print("\nDraw box with mouse")
    print("Press ENTER to confirm")
    print("Press R to redraw")
    print("Press Q to skip")

    while True:

        cv2.imshow(window_name, img)

        key = cv2.waitKey(1) & 0xFF

        # ENTER
        if key == 13 and box_drawn:
            break

        # R
        elif key == ord("r"):

            img = clone.copy()

            box_drawn = False

            print("Redraw box")

        # Q
        elif key == ord("q"):

            cv2.destroyAllWindows()

            return [0.5, 0.5, 0.5, 0.5]

    cv2.destroyAllWindows()

    h, w = clone.shape[:2]

    x1 = min(ix, fx)
    y1 = min(iy, fy)

    x2 = max(ix, fx)
    y2 = max(iy, fy)

    # Convert to YOLO format
    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h

    bw = (x2 - x1) / w
    bh = (y2 - y1) / h

    box = [
        round(cx, 6),
        round(cy, 6),
        round(bw, 6),
        round(bh, 6)
    ]

    print("\nBox Selected:")
    print(box)

    return box