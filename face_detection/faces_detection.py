from mtcnn.mtcnn import MTCNN
import cv2
import dlib
import numpy as np
import os

# ------------------ DETECTORS ------------------ #

detector1 = MTCNN()
detector2 = dlib.get_frontal_face_detector()

configFile = "face_detection/deploy.prototxt"
modelFile = "face_detection/res10_300x300_ssd_iter_140000.caffemodel"
net = cv2.dnn.readNetFromCaffe(configFile, modelFile)

classifier2 = cv2.CascadeClassifier(
    "face_detection/models/haarcascade_frontalface2.xml"
)

# ------------------ IMAGE FOLDER ------------------ #

images_path = "face_detection/faces"
images = os.listdir(images_path)

# ------------------ PROCESS EACH IMAGE ------------------ #

for image in images:
    img = cv2.imread(os.path.join(images_path, image))

    if img is None:
        continue

    height, width = img.shape[:2]
    img1 = img.copy()
    img2 = img.copy()
    img3 = img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # -------- MTCNN -------- #
    faces1 = detector1.detect_faces(img_rgb)

    # -------- DLIB -------- #
    faces2 = detector2(gray, 2)

    # -------- OPENCV DNN -------- #
    blob = cv2.dnn.blobFromImage(
        cv2.resize(img, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 117.0, 123.0)
    )
    net.setInput(blob)
    faces3 = net.forward()

    # -------- HAAR -------- #
    faces4 = classifier2.detectMultiScale(gray)

    # ------------------ DRAW BOXES ------------------ #

    # MTCNN
    for result in faces1:
        x, y, w, h = result['box']
        x1, y1 = x + w, y + h
        cv2.rectangle(img, (x, y), (x1, y1), (0, 0, 255), 2)

    # DLIB
    for result in faces2:
        x = result.left()
        y = result.top()
        x1 = result.right()
        y1 = result.bottom()
        cv2.rectangle(img1, (x, y), (x1, y1), (0, 0, 255), 2)

    # OPENCV DNN
    for i in range(faces3.shape[2]):
        confidence = faces3[0, 0, i, 2]
        if confidence > 0.5:
            box = faces3[0, 0, i, 3:7] * np.array(
                [width, height, width, height]
            )
            (x, y, x1, y1) = box.astype("int")
            cv2.rectangle(img2, (x, y), (x1, y1), (0, 0, 255), 2)

    # HAAR
    for result in faces4:
        x, y, w, h = result
        x1, y1 = x + w, y + h
        cv2.rectangle(img3, (x, y), (x1, y1), (0, 0, 255), 2)

    # ------------------ SHOW RESULTS ------------------ #

    cv2.imshow("MTCNN", img)
    cv2.imshow("DLIB", img1)
    cv2.imshow("DNN", img2)
    cv2.imshow("HAAR", img3)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
