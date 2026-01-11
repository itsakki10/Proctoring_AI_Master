# ✅ STABLE & CRASH-PROOF REAL-TIME FACE SPOOFING DETECTION

import cv2
import numpy as np
from face_detector import get_face_detector, find_faces

# -----------------------------
# SPOOF ANALYSIS FUNCTION
# -----------------------------

def spoof_score(face_img, prev_gray=None):
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # ✅ 1. MOTION DETECTION (SAFE)
    motion = 5.0
    if prev_gray is not None:
        prev_gray = cv2.resize(prev_gray, (gray.shape[1], gray.shape[0]))
        diff = cv2.absdiff(gray, prev_gray)
        motion = np.mean(diff)

    # ✅ 2. REFLECTION DETECTION
    hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
    reflection = np.mean(hsv[:, :, 2])

    # ✅ 3. TEXTURE DETECTION
    texture = cv2.Laplacian(gray, cv2.CV_64F).var()

    return motion, reflection, texture, gray


# -----------------------------
# INITIALIZATION
# -----------------------------

print("✅ ACCURATE AI FACE SPOOFING ACTIVE (Press Q to Exit)")

face_model = get_face_detector()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

spoof_history = []
prev_gray_face = None


# -----------------------------
# MAIN LOOP
# -----------------------------

while True:
    ret, img = cap.read()
    if not ret:
        break

    faces = find_faces(img, face_model)

    for x, y, x1, y1 in faces:
        roi = img[y:y1, x:x1]

        if roi.size == 0:
            continue

        motion, reflection, texture, gray_face = spoof_score(roi, prev_gray_face)

        # ✅ HYBRID SPOOF DECISION
        spoof_vote = 0

        if motion < 2.5:
            spoof_vote += 1
        if reflection > 165:
            spoof_vote += 1
        if texture < 18:
            spoof_vote += 1

        spoof_history.append(spoof_vote >= 2)

        if len(spoof_history) > 10:
            spoof_history.pop(0)

        spoof_ratio = sum(spoof_history) / len(spoof_history)

        if spoof_ratio > 0.6:
            label = "SPOOF"
            color = (0, 0, 255)
        else:
            label = "REAL"
            color = (0, 255, 0)

        # ✅ DRAW OUTPUT
        cv2.rectangle(img, (x, y), (x1, y1), color, 2)
        cv2.putText(img, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # ✅ DEBUG VALUES (VERY IMPORTANT FOR YOU)
        cv2.putText(img, f"Motion: {motion:.2f}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(img, f"Reflect: {reflection:.1f}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(img, f"Texture: {texture:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        prev_gray_face = gray_face.copy()

    cv2.imshow("Stable Face Spoofing", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("✅ Face Spoofing Stopped")
        break

cap.release()
cv2.destroyAllWindows()
