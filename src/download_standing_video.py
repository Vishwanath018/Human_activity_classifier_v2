from pathlib import Path
from urllib.request import Request, urlopen

folder = Path("data/demo_videos")
folder.mkdir(parents=True, exist_ok=True)

url = "https://commons.wikimedia.org/wiki/Special:Redirect/file/A_participant_on_the_street_of_Lagos_talks_about_Wikipedia_2.webm"

request = Request(url, headers={"User-Agent": "HumanActivityClassifier/1.0"})

print("Downloading standing and talking video...")

with urlopen(request, timeout=180) as response:
    data = response.read()

if len(data) < 1000000:
    raise RuntimeError("Downloaded file is too small")

path = folder / "standing_talking.webm"
path.write_bytes(data)

print("Download completed:", path.resolve())
print("Size:", round(len(data) / (1024 * 1024), 2), "MB")
