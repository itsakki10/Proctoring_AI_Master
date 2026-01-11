import cv2
import numpy as np

NET_CONFIG = "models/yolov3.cfg"
NET_WEIGHTS = "models/yolov3.weights"
CLASSES_FILE = "models/coco.names"

net = cv2.dnn.readNet(NET_WEIGHTS, NET_CONFIG)

with open(CLASSES_FILE, "r") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

print("✅ YOLO Model Loaded Successfully")

def detect_phone_and_person(video_url=None, show_window=True):

    print("✅ Person & Phone Detection Started")

    if video_url:
        cap = cv2.VideoCapture(video_url)
    else:
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("❌ Webcam not accessible")
        return

    print("✅ Press Q to Exit (Person & Phone)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        height, width, _ = frame.shape

        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (416, 416),
            swapRB=True, crop=False
        )
        net.setInput(blob)
        detections = net.forward(output_layers)

        boxes = []
        confidences = []
        class_ids = []

        for output in detections:
            for detect in output:
                scores = detect[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > 0.6:
                    center_x = int(detect[0] * width)
                    center_y = int(detect[1] * height)
                    w = int(detect[2] * width)
                    h = int(detect[3] * height)

                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)

                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.6, 0.4)

        person_count = 0
        phone_found = False

        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = classes[class_ids[i]]
                conf = confidences[i]

                if label == "person":
                    person_count += 1
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(
                        frame, f"Person {round(conf, 2)}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2
                    )

                if label == "cell phone":
                    phone_found = True
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(
                        frame, f"Mobile {round(conf, 2)}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2
                    )

        if person_count >= 2:
            cv2.putText(
                frame, "⚠ MULTIPLE PEOPLE DETECTED", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 255), 3
            )

        if phone_found:
            cv2.putText(
                frame, "⚠ MOBILE PHONE DETECTED", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 255), 3
            )

        cv2.putText(
            frame, f"Persons: {person_count}", (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9,
            (255, 255, 0), 2
        )

        if show_window:
            cv2.imshow("Person & Mobile Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("✅ Person & Phone Detection Stopped")
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_phone_and_person(show_window=True)
