import sys
import argparse
from pathlib import Path
from collections import defaultdict, deque

import cv2
import torch
import numpy as np
from torchvision import transforms
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DEVICE, IMAGE_SIZE, MODEL_PATH
from model import build_model


def load_classifier():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, checkpoint["classes"]


def classify_person(crop, model, transform):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = transform(rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]

    return probabilities.cpu().numpy()


def calculate_motion(history, body_height):
    if len(history) < 15:
        return 0.0

    points = np.array(list(history), dtype=np.float32)

    differences = np.diff(points, axis=0)
    distances = np.linalg.norm(differences, axis=1)

    total_distance = np.sum(distances)

    return float(total_distance / max(body_height, 1))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source", required=True)

    parser.add_argument(
        "--output",
        default="outputs/predictions/final_activity_demo.mp4"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.40
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    print("Loading MobileNetV2 classifier...")

    classifier, classes = load_classifier()

    standing_index = classes.index("standing")
    walking_index = classes.index("walking")

    print("Loading YOLO detector...")

    detector = YOLO("yolo11n.pt")

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError("Cannot open video source.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 20

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Cannot create output video.")

    prediction_history = defaultdict(
        lambda: deque(maxlen=15)
    )

    position_history = defaultdict(
        lambda: deque(maxlen=30)
    )

    height_history = defaultdict(
        lambda: deque(maxlen=30)
    )

    frame_number = 0

    print("Starting human activity recognition...")
    print("Press Q to stop.")

    while True:

        success, frame = capture.read()

        if not success:
            break

        frame_number += 1

        results = detector.track(
            frame,
            persist=True,
            classes=[0],
            conf=args.confidence,
            imgsz=args.imgsz,
            tracker="bytetrack.yaml",
            verbose=False,
            device=DEVICE
        )

        visible_people = 0
        standing_count = 0
        walking_count = 0

        if results and results[0].boxes is not None:

            boxes = results[0].boxes

            if boxes.id is not None:

                coordinates = boxes.xyxy.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int)

                for box, track_id in zip(coordinates, ids):

                    x1, y1, x2, y2 = box

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)

                    box_width = x2 - x1
                    box_height = y2 - y1

                    if box_width < 35 or box_height < 80:
                        continue

                    if box_height / max(box_width, 1) < 1.0:
                        continue

                    crop = frame[y1:y2, x1:x2]

                    if crop.size == 0:
                        continue

                    probabilities = classify_person(
                        crop,
                        classifier,
                        transform
                    )

                    model_walking_probability = float(
                        probabilities[walking_index]
                    )

                    prediction_history[track_id].append(
                        model_walking_probability
                    )

                    model_probability = float(
                        np.mean(prediction_history[track_id])
                    )

                    center_point = (
                        (x1 + x2) / 2,
                        (y1 + y2) / 2
                    )

                    position_history[track_id].append(
                        center_point
                    )

                    height_history[track_id].append(
                        box_height
                    )

                    average_height = float(
                        np.mean(height_history[track_id])
                    )

                    motion = calculate_motion(
                        position_history[track_id],
                        average_height
                    )

                    motion_probability = float(
                        np.clip(
                            (motion - 0.025) / (0.15 - 0.025),
                            0.0,
                            1.0
                        )
                    )

                    if len(position_history[track_id]) < 15:
                        combined_probability = model_probability
                    else:
                        combined_probability = (
                            0.35 * model_probability
                            + 0.65 * motion_probability
                        )

                    combined_probability = float(
                        np.clip(
                            combined_probability,
                            0.0,
                            1.0
                        )
                    )

                    if combined_probability >= 0.5:

                        label = "WALKING"
                        confidence = combined_probability * 100
                        color = (0, 200, 0)

                        walking_count += 1

                    else:

                        label = "STANDING"
                        confidence = (1 - combined_probability) * 100
                        color = (255, 180, 0)

                        standing_count += 1

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    text = (
                        f"ID {track_id} | "
                        f"{label} | {confidence:.1f}%"
                    )

                    font_scale = 0.55
                    thickness = 2

                    text_size = cv2.getTextSize(
                        text,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        thickness
                    )[0]

                    label_y = max(
                        y1,
                        text_size[1] + 12
                    )

                    cv2.rectangle(
                        frame,
                        (
                            x1,
                            label_y - text_size[1] - 12
                        ),
                        (
                            min(
                                width,
                                x1 + text_size[0] + 12
                            ),
                            label_y + 3
                        ),
                        color,
                        -1
                    )

                    cv2.putText(
                        frame,
                        text,
                        (x1 + 5, label_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (0, 0, 0),
                        thickness
                    )

                    visible_people += 1

        cv2.rectangle(
            frame,
            (10, 10),
            (390, 115),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"PEOPLE DETECTED: {visible_people}",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"STANDING: {standing_count}",
            (20, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 180, 0),
            2
        )

        cv2.putText(
            frame,
            f"WALKING: {walking_count}",
            (20, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 0),
            2
        )

        cv2.imshow(
            "Human Activity Recognition",
            frame
        )

        writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    print("Finished.")
    print("Output:", output.resolve())


if __name__ == "__main__":
    main()
