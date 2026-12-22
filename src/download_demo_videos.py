from pathlib import Path
from urllib.request import Request, urlopen
import cv2

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "demo_videos"
FOLDER.mkdir(parents=True, exist_ok=True)

VIDEOS = {
    "walking_fullbody.webm": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Big_City_Life.webm",
    "standing_fullbody.webm": "https://commons.wikimedia.org/wiki/Special:Redirect/file/People_waiting_to_cross_the_street.webm"
}

for filename, url in VIDEOS.items():
    destination = FOLDER / filename

    print(f"\nDownloading {filename}")

    request = Request(
        url,
        headers={"User-Agent": "HumanActivityClassifier/1.0"}
    )

    try:
        with urlopen(request, timeout=300) as response:
            data = response.read()

        if len(data) < 100000:
            raise ValueError("Invalid download")

        destination.write_bytes(data)

        capture = cv2.VideoCapture(str(destination))

        if not capture.isOpened():
            raise ValueError("OpenCV cannot open downloaded video")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)

        capture.release()

        print("Saved:", destination)
        print("Resolution:", width, "x", height)
        print("Duration:", round(frames / fps, 2) if fps else 0)
        print("Size:", round(len(data) / 1048576, 2), "MB")

    except Exception as error:
        print("ERROR:", error)

print("\nAll downloads processed.")
