import cv2
from pathlib import Path

folder = Path("data/demo_videos")
output = Path("outputs/video_previews/new_demos")
output.mkdir(parents=True, exist_ok=True)

for name in ["walking_new.mp4", "standing_new.mp4"]:
    path = folder / name
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        print("Cannot open:", name)
        continue

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("\nPreviewing:", name)

    for i, fraction in enumerate([0.1, 0.3, 0.5, 0.7, 0.9]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * fraction))
        success, frame = cap.read()

        if success:
            destination = output / f"{path.stem}_{i+1}.jpg"
            cv2.imwrite(str(destination), frame)

    cap.release()

print("\nPreview images created successfully.")
