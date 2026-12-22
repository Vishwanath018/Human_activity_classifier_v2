import cv2
from pathlib import Path

folder = Path("outputs/video_previews")
files = sorted(folder.glob("*.jpg"))

thumbnails = []

for path in files:
    image = cv2.imread(str(path))
    if image is None:
        continue

    image = cv2.resize(image, (480, 270))
    cv2.putText(image, path.stem, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    thumbnails.append(image)

rows = []

for i in range(0, len(thumbnails), 2):
    rows.append(cv2.hconcat(thumbnails[i:i + 2]))

sheet = cv2.vconcat(rows)
cv2.imwrite("outputs/video_previews/contact_sheet.jpg", sheet)

print("Contact sheet created.")
