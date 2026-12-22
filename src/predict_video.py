import sys
import argparse
from pathlib import Path
import cv2
import torch
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DEVICE, IMAGE_SIZE, MODEL_PATH
from model import build_model

def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, checkpoint["classes"]

def predict(frame, model, transform, classes):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)[0]
        confidence, predicted = torch.max(probabilities, dim=0)

    return classes[predicted.item()], confidence.item()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    print("Loading trained model...")
    model, classes = load_model()
    print("Model loaded successfully.")
    print("Classes:", classes)
    print("Device:", DEVICE)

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
        raise RuntimeError("Unable to open video source.")

    writer = None

    if args.output:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 20
        writer = cv2.VideoWriter(
            args.output,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

    print("Starting live inference. Press Q to quit.")

    frame_count = 0
    predicted_label = "Initializing"
    confidence = 0.0

    while True:
        success, frame = capture.read()

        if not success:
            break

        frame_count += 1

        if frame_count % 3 == 0 or predicted_label == "Initializing":
            predicted_label, confidence = predict(
                frame, model, transform, classes
            )

        cv2.rectangle(frame, (10, 10), (420, 75), (0, 0, 0), -1)

        cv2.putText(
            frame,
            f"{predicted_label.upper()} | {confidence * 100:.1f}%",
            (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.imshow("Human Activity Classification", frame)

        if writer is not None:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()
    print("Inference completed.")

if __name__ == "__main__":
    main()
