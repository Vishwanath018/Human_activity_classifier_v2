import cv2
from pathlib import Path

folder = Path("data/demo_videos")

for path in folder.glob("*.webm"):
    cap = cv2.VideoCapture(str(path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    print("\nVIDEO:", path.name)
    print("Resolution:", width, "x", height)
    print("Duration:", round(frames / fps, 2) if fps else 0)
    print("Frames:", frames)

    cap.release()
