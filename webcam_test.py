import cv2

camera = cv2.VideoCapture(0)

print("Camera opened:", camera.isOpened())

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read webcam frame")
        break

    cv2.imshow("Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
