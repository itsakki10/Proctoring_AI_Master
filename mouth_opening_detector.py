# ✅ REAL-TIME MOUTH OPENING DETECTOR (MEDIAPIPE VERSION - FASTAPI SAFE)

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_LOGLEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np


# -----------------------------
# ✅ MOUTH OPENING FUNCTION (FASTAPI + STANDALONE SAFE)
# -----------------------------
def mouth_opening_detector(video_url=None, show_window=True):

    print("✅ Mouth Opening Detector Started (MediaPipe)")

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # ✅ Important mouth landmarks
    UPPER_LIP = 13
    LOWER_LIP = 14

    if video_url:
        cap = cv2.VideoCapture(video_url)
    else:
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not accessible for Mouth Detector")
        face_mesh.close()
        return

    print("✅ Press Q to Exit (Mouth Detector)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        status = "Mouth Closed"

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark

            upper_y = int(lm[UPPER_LIP].y * h)
            lower_y = int(lm[LOWER_LIP].y * h)

            mouth_gap = abs(lower_y - upper_y)

            # ✅ Tuned Threshold
            if mouth_gap > 18:
                status = "Mouth Open"
            else:
                status = "Mouth Closed"

            cv2.circle(frame, (int(lm[UPPER_LIP].x * w), upper_y), 4, (0, 0, 255), -1)
            cv2.circle(frame, (int(lm[LOWER_LIP].x * w), lower_y), 4, (0, 0, 255), -1)

        cv2.putText(
            frame, status, (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0, 255, 255), 2
        )

        # ✅ SHOW WINDOW ONLY IN STANDALONE MODE
        if show_window:
            cv2.imshow("Mouth Opening Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("✅ Mouth Detector Stopped")
                break

    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()


# -----------------------------
# ✅ STANDALONE SUPPORT
# -----------------------------
if __name__ == "__main__":
    mouth_opening_detector(show_window=True)
