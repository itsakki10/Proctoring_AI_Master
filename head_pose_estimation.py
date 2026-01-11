# ✅ REAL-TIME HEAD POSE ESTIMATION (MEDIAPIPE VERSION - FASTAPI SAFE)

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_LOGLEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np


# -----------------------------
# ✅ HEAD POSE FUNCTION (FASTAPI + STANDALONE SAFE)
# -----------------------------
def detect_head_pose(video_url=None, show_window=True):

    print("✅ Head Pose Detection Started (MediaPipe)")

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # ✅ IMPORTANT FACIAL LANDMARKS
    NOSE_TIP = 1
    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263

    if video_url:
        cap = cv2.VideoCapture(video_url)
    else:
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not accessible for Head Pose")
        face_mesh.close()
        return

    print("✅ Press Q to Exit (Head Pose)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        direction = "Detecting..."

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark

            nose_x = int(lm[NOSE_TIP].x * w)
            nose_y = int(lm[NOSE_TIP].y * h)

            left_eye_x = int(lm[LEFT_EYE_OUTER].x * w)
            right_eye_x = int(lm[RIGHT_EYE_OUTER].x * w)

            eye_center_x = (left_eye_x + right_eye_x) // 2
            offset = nose_x - eye_center_x

            # ✅ FINAL TUNED THRESHOLDS
            if offset > 18:
                direction = "Looking Right"
            elif offset < -18:
                direction = "Looking Left"
            else:
                direction = "Looking Center"

            cv2.circle(frame, (nose_x, nose_y), 5, (0, 0, 255), -1)

        cv2.putText(
            frame, direction, (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0, 255, 255), 2
        )

        # ✅ SHOW WINDOW ONLY IN STANDALONE MODE
        if show_window:
            cv2.imshow("Head Pose Estimation", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("✅ Head Pose Stopped")
                break

    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()


# -----------------------------
# ✅ STANDALONE SUPPORT
# -----------------------------
if __name__ == "__main__":
    detect_head_pose(show_window=True)
