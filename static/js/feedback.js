const stage = document.querySelector("#annotationStage");
const image = document.querySelector("#reviewImage");
const boxLayer = document.querySelector("#boxLayer");
const drawLayer = document.querySelector("#drawLayer");
const feedbackForm = document.querySelector("#feedbackForm");
const feedbackPayload = document.querySelector("#feedbackPayload");
const undoBoxButton = document.querySelector("#undoBox");
const newBoxClass = document.querySelector("#newBoxClass");
const addLabelModeButton = document.querySelector("#addLabelMode");
const manualLabels = document.querySelector("#manualLabels");

const detections = JSON.parse(stage.dataset.detections || "[]");
const manualBoxes = [];

let draftBox = null;
let dragStart = null;
let addLabelMode = false;

function yoloToPercent(box) {
    const [cx, cy, bw, bh] = box;

    return {
        left: (cx - bw / 2) * 100,
        top: (cy - bh / 2) * 100,
        width: bw * 100,
        height: bh * 100,
    };
}

function pointerToImagePoint(event) {
    const rect = image.getBoundingClientRect();
    const x = Math.min(Math.max(event.clientX - rect.left, 0), rect.width);
    const y = Math.min(Math.max(event.clientY - rect.top, 0), rect.height);

    return {
        x: x / rect.width,
        y: y / rect.height,
    };
}

function pointsToYoloBox(start, end) {
    const x1 = Math.min(start.x, end.x);
    const y1 = Math.min(start.y, end.y);
    const x2 = Math.max(start.x, end.x);
    const y2 = Math.max(start.y, end.y);

    return [
        (x1 + x2) / 2,
        (y1 + y2) / 2,
        x2 - x1,
        y2 - y1,
    ];
}

function drawBox(box, label, className, detectionId) {
    const rect = yoloToPercent(box);
    const element = document.createElement("button");

    element.type = "button";
    element.className = className;
    element.dataset.label = label;
    element.style.left = `${rect.left}%`;
    element.style.top = `${rect.top}%`;
    element.style.width = `${rect.width}%`;
    element.style.height = `${rect.height}%`;
    const labelElement = document.createElement("span");

    labelElement.className = "box-label";
    labelElement.textContent = label;
    element.appendChild(labelElement);

    if (detectionId !== undefined) {
        element.addEventListener("click", () => {
            document
                .querySelector(`[data-detection-id="${detectionId}"]`)
                ?.scrollIntoView({ behavior: "smooth", block: "center" });
        });
    }

    boxLayer.appendChild(element);

    return element;
}

function renderManualLabels() {
    manualLabels.innerHTML = "";

    if (!manualBoxes.length) {
        manualLabels.hidden = true;
        return;
    }

    manualLabels.hidden = false;

    manualBoxes.forEach((box, index) => {
        const item = document.createElement("div");
        const label = document.createElement("span");
        const select = document.createElement("select");
        const remove = document.createElement("button");

        item.className = "manual-label-item";
        label.textContent = `Box ${index + 1}`;

        JSON.parse(stage.dataset.classes || "[]").forEach((className) => {
            const option = document.createElement("option");

            option.value = className;
            option.textContent = className.replaceAll("_", " ");
            option.selected = className === box.cls_name;
            select.appendChild(option);
        });

        select.addEventListener("change", () => {
            box.cls_name = select.value;
            renderBoxes();
        });

        remove.type = "button";
        remove.className = "icon-button";
        remove.textContent = "Remove";
        remove.addEventListener("click", () => {
            manualBoxes.splice(index, 1);
            renderBoxes();
        });

        item.append(label, select, remove);
        manualLabels.appendChild(item);
    });
}

function renderBoxes() {
    boxLayer.innerHTML = "";

    detections.forEach((detection) => {
        const card = document.querySelector(
            `[data-detection-id="${detection.idx}"]`
        );
        const status = card?.querySelector('[data-field="status"]').value;
        const className = card?.querySelector('[data-field="class"]').value;

        if (status !== "discard") {
            drawBox(
                detection.yolo_box,
                className.replaceAll("_", " "),
                status === "relabel" ? "review-box is-relabel" : "review-box",
                detection.idx
            );
        }
    });

    manualBoxes.forEach((box, index) => {
        drawBox(
            box.yolo_box,
            box.cls_name.replaceAll("_", " "),
            "review-box is-manual",
            `manual-${index}`
        );
    });

    if (draftBox) {
        drawBox(
            draftBox,
            newBoxClass.value.replaceAll("_", " "),
            "review-box is-draft"
        );
    }

    renderManualLabels();
}

function buildPayload() {
    const reviewedDetections = detections.map((detection) => {
        const card = document.querySelector(
            `[data-detection-id="${detection.idx}"]`
        );
        const status = card.querySelector('[data-field="status"]').value;
        const clsName = card.querySelector('[data-field="class"]').value;

        return {
            status,
            cls_name: clsName,
            conf: detection.conf,
            yolo_box: detection.yolo_box,
        };
    });

    return [
        ...reviewedDetections,
        ...manualBoxes.map((box) => ({
            status: "correct",
            cls_name: box.cls_name,
            conf: 1,
            yolo_box: box.yolo_box,
        })),
    ];
}

document.querySelectorAll(".review-controls select").forEach((select) => {
    select.addEventListener("change", () => {
        const card = select.closest(".review-card");
        const status = card.querySelector('[data-field="status"]').value;

        card.classList.toggle("is-discarded", status === "discard");
        card.classList.toggle("is-relabelled", status === "relabel");
        renderBoxes();
    });
});

stage.addEventListener("pointerdown", (event) => {
    if (!addLabelMode) {
        return;
    }

    if (event.target !== drawLayer) {
        return;
    }

    dragStart = pointerToImagePoint(event);
    drawLayer.setPointerCapture(event.pointerId);
});

drawLayer.addEventListener("pointermove", (event) => {
    if (!dragStart) {
        return;
    }

    draftBox = pointsToYoloBox(dragStart, pointerToImagePoint(event));
    renderBoxes();
});

drawLayer.addEventListener("pointerup", (event) => {
    if (!dragStart) {
        return;
    }

    const box = pointsToYoloBox(dragStart, pointerToImagePoint(event));
    const [, , width, height] = box;

    if (width > 0.01 && height > 0.01) {
        manualBoxes.push({
            cls_name: newBoxClass.value,
            yolo_box: box,
        });
    }

    addLabelMode = false;
    stage.classList.remove("is-drawing");
    addLabelModeButton.classList.remove("is-active");
    addLabelModeButton.textContent = "Add Missing Label";
    draftBox = null;
    dragStart = null;
    renderBoxes();
});

addLabelModeButton.addEventListener("click", () => {
    addLabelMode = !addLabelMode;
    stage.classList.toggle("is-drawing", addLabelMode);
    addLabelModeButton.classList.toggle("is-active", addLabelMode);
    addLabelModeButton.textContent = addLabelMode
        ? "Draw Box Now"
        : "Add Missing Label";
});

undoBoxButton.addEventListener("click", () => {
    manualBoxes.pop();
    renderBoxes();
});

feedbackForm.addEventListener("submit", () => {
    feedbackPayload.value = JSON.stringify(buildPayload());
    feedbackForm.querySelector('[type="submit"]').textContent = "Saving...";
});

if (image.complete) {
    renderBoxes();
} else {
    image.addEventListener("load", renderBoxes);
}
