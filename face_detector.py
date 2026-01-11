# -*- coding: utf-8 -*-
"""
Real-Time Face Detector using OpenCV DNN
Fixed and made executable for webcam use
"""

import cv2
import numpy as np


# -------------------------------------------------
# Load Face Detection Model
# -------------------------------------------------

def get_face_detector(modelFile=None, configFile=None, quantized=False):

    if quantized:
        if modelFile is None:
            modelFile = "models/opencv_face_detector_uint8.pb"
        if configFile is None:
            configFile = "models/opencv_face_detector.pbtxt"
        model = cv2.dnn.readNetFromTensorflow(modelFile, configFile)

    else:
        if modelFile is None:
            modelFile = "face_detection/res10_300x300_ssd_iter_140000.caffemodel"
        if configFile is None:
            configFile = "face_detection/deploy.prototxt"
        model = cv2.dnn.readNetFromCaffe(configFile, modelFile)

    return model


# -------------------------------------------------
# Detect Faces in Frame
# -------------------------------------------------

def find_faces(img, model):

    h, w = img.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(img, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    model.setInput(blob)
    res = model.forward()

    faces = []

    for i in range(res.shape[2]):
        confidence = res[0, 0, i, 2]

        if confidence > 0.5:
            box = res[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x, y, x1, y1) = box.astype("int")
            faces.append([x, y, x1, y1])

    return faces


# -------------------------------------------------
# Draw Face Boxes
# -------------------------------------------------

def draw_faces(img, faces):

    for x, y, x1, y1 in faces:
        cv2.rectangle(img, (x, y), (x1, y1), (0, 0, 255), 2)


# -------------------------------------------------
# ✅✅✅ REAL-TIME WEBCAM EXECUTION ✅✅✅
# -------------------------------------------------

if __name__ == "__main__":

    print("✅ Starting Real-Time Face Detector...")

    model = get_face_detector()

    cap = cv2.VideoCapture(0)

    # Backup Camera Index
    if not cap.isOpened():
        print("⚠ Camera index 0 failed, trying index 1...")
        cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("❌ Camera not accessible. Exiting.")
        exit()

    print("✅ Camera opened successfully!")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("❌ Failed to grab frame")
            break

        faces = find_faces(frame, model)
        draw_faces(frame, faces)

        cv2.imshow("Real-Time Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("✅ Exiting Face Detector...")
            break

    cap.release()
    cv2.destroyAllWindows()
