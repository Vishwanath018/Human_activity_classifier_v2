import cv2
from pathlib import Path

source = Path("data/demo_videos")
output = Path("outputs/video_previews")
output.mkdir(parents=True, exist_ok=True)

for filename in ["WALKING_CITY_NEW.webm", "STANDING_SCENE_NEW.webm"]:
    path = source / filename
    cap = cv2.VideoCapture(str(path))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    positions = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]

    print("\n", filename)

    for index, position in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * position))
        success, frame = cap.read()

        if success:
            destination = output / f"{path.stem}_{index + 1}.jpg"
            cv2.imwrite(str(destination), frame)
            print(destination)

    cap.release()
