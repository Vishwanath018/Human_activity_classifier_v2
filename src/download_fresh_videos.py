from pathlib import Path
from urllib.request import Request, urlopen
import cv2

root = Path(__file__).resolve().parent.parent
folder = root / "data" / "demo_videos"
folder.mkdir(parents=True, exist_ok=True)

videos = {
    "WALKING_CITY_NEW.webm": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Big_City_Life.webm",
    "STANDING_SCENE_NEW.webm": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Wikimania_2017_b-roll.webm"
}

for filename, url in videos.items():
    path = folder / filename
    print("\nDownloading:", filename)

    request = Request(url, headers={"User-Agent": "ActivityRecognitionDemo/1.0"})

    with urlopen(request, timeout=300) as response:
        data = response.read()

    path.write_bytes(data)

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Invalid video: {filename}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    print("File:", path)
    print("Resolution:", width, "x", height)
    print("Duration:", round(frames / fps, 2) if fps else "Unknown")
    print("Size:", round(len(data) / 1048576, 2), "MB")

print("\nDOWNLOADS COMPLETE")
