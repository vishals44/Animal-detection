from ultralytics import YOLO
import cv2

print("Loading model...")

model = YOLO("runs/detect/train21/weights/best.pt")

print("Opening camera...")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Camera not detected")
    exit()

print("Camera started successfully")

CONF_THRESHOLD = 0.80

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    results = model(frame)

    boxes = results[0].boxes

    match_found = False

    if boxes is not None and len(boxes) > 0:

        for box in boxes:

            conf = float(box.conf[0])
            cls = int(box.cls[0])

            if conf >= CONF_THRESHOLD:

                match_found = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                label = model.names[cls] + f" {conf:.2f}"

                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

                cv2.putText(frame, label,
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0,255,0),
                            2)

    if not match_found:
        cv2.putText(frame, "No Match", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,0,255), 2)

    cv2.imshow("Animal Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()