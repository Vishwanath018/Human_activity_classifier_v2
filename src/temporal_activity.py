import argparse
import sys
from pathlib import Path
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO


def calculate_motion(points):
    if len(points) < 12:
        return 0.0

    values = np.array(points, dtype=np.float32)

    movement = []

    for i in range(1, len(values)):
        previous = values[i - 1]
        current = values[i]

        distance = np.linalg.norm(current - previous, axis=1)
        movement.append(np.mean(distance))

    return float(np.mean(movement))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--output", default="outputs/predictions/temporal_result.mp4")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    print("Loading YOLO pose model...")
    model = YOLO("yolo11n-pose.pt")

    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError("Unable to open video.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 20

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Unable to create output video.")

    histories = defaultdict(lambda: deque(maxlen=16))
    labels = defaultdict(lambda: deque(maxlen=5))
    frame_count = 0

    print("Temporal activity recognition started.")
    print("Press Q to stop.")

    while True:
        success, frame = capture.read()

        if not success:
            break

        frame_count += 1

        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=args.confidence,
            imgsz=args.imgsz,
            tracker="bytetrack.yaml",
            verbose=False
        )

        count = 0

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            keypoints = results[0].keypoints

            if boxes.id is not None and keypoints is not None:
                coordinates = boxes.xyxy.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int)
                poses = keypoints.xy.cpu().numpy()

                if keypoints.conf is not None:
                    pose_conf = keypoints.conf.cpu().numpy()
                else:
                    pose_conf = np.ones(poses.shape[:2])

                for box, track_id, pose, confidence in zip(
                    coordinates, ids, poses, pose_conf
                ):
                    x1, y1, x2, y2 = box

                    box_width = max(1, x2 - x1)
                    box_height = max(1, y2 - y1)

                    normalized = []

                    for index in [15, 16]:
                        if confidence[index] > 0.35:
                            px, py = pose[index]
                            normalized.append([
                                (px - x1) / box_width,
                                (py - y1) / box_height
                            ])
                        else:
                            normalized.append([np.nan, np.nan])

                    if not np.isnan(normalized).any():
                        histories[track_id].append(normalized)

                    if len(histories[track_id]) >= 12:
                        motion = calculate_motion(histories[track_id])
                        current_label = "WALKING" if motion > 0.018 else "STANDING"
                        confidence_value = min(
                            99.0,
                            65.0 + abs(motion - 0.018) * 1000
                        )
                    else:
                        motion = 0.0
                        current_label = "ANALYZING"
                        confidence_value = 0.0

                    labels[track_id].append(current_label)

                    if current_label != "ANALYZING":
                        final_label = max(
                            set(labels[track_id]),
                            key=labels[track_id].count
                        )
                    else:
                        final_label = current_label

                    color = (0, 255, 0) if final_label == "WALKING" else (255, 180, 0)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    text = f"ID {track_id} | {final_label} | Motion {motion:.3f}"

                    cv2.rectangle(
                        frame,
                        (x1, max(0, y1 - 30)),
                        (min(width, x1 + 350), y1),
                        color,
                        -1
                    )

                    cv2.putText(
                        frame,
                        text,
                        (x1 + 5, max(20, y1 - 9)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 0),
                        2
                    )

                    count += 1

        cv2.rectangle(frame, (10, 10), (350, 55), (0, 0, 0), -1)

        cv2.putText(
            frame,
            f"PEOPLE DETECTED: {count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow("Temporal Human Activity Recognition", frame)
        writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    writer.release()
    cv2.destroyAllWindows()

    print("Saved:", output.resolve())


if __name__ == "__main__":
    main()
