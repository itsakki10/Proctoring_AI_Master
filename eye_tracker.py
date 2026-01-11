import cv2
import mediapipe as mp
import numpy as np


def get_gaze_direction(left_iris, right_iris,
                       left_bounds, right_bounds):

    lx, ly = left_iris
    rx, ry = right_iris

    lel, ler, let, leb = left_bounds
    rel, rer, ret, reb = right_bounds

    if (ler - lel) == 0 or (rer - rel) == 0 or (leb - let) == 0 or (reb - ret) == 0:
        return "Detecting..."

    left_x_ratio = (lx - lel) / (ler - lel)
    right_x_ratio = (rx - rel) / (rer - rel)

    left_y_ratio = (ly - let) / (leb - let)
    right_y_ratio = (ry - ret) / (reb - ret)

    x_ratio = (left_x_ratio + right_x_ratio) / 2
    y_ratio = (left_y_ratio + right_y_ratio) / 2

    if x_ratio < 0.38:
        return "Looking Left"
    elif x_ratio > 0.62:
        return "Looking Right"
    elif y_ratio < 0.40:
        return "Looking Up"
    elif y_ratio > 0.68:
        return "Looking Down"
    else:
        return "Looking Center"


def track_eye(video_url=None):

    print("✅ Starting Eye Tracking with PRO Gaze Detection")

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    LEFT_IRIS = [474, 475, 476, 477]
    RIGHT_IRIS = [469, 470, 471, 472]

    L_LEFT = 33
    L_RIGHT = 133
    L_TOP = 159
    L_BOTTOM = 145

    R_LEFT = 362
    R_RIGHT = 263
    R_TOP = 386
    R_BOTTOM = 374

    if video_url:
        cap = cv2.VideoCapture(video_url)
    else:
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not accessible")
        return

    print("✅ Press Q to Exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        gaze_text = "Detecting..."

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark

            left_iris = np.mean(
                [(int(lm[i].x * w), int(lm[i].y * h)) for i in LEFT_IRIS],
                axis=0
            ).astype(int)

            right_iris = np.mean(
                [(int(lm[i].x * w), int(lm[i].y * h)) for i in RIGHT_IRIS],
                axis=0
            ).astype(int)

            left_bounds = (
                int(lm[L_LEFT].x * w),
                int(lm[L_RIGHT].x * w),
                int(lm[L_TOP].y * h),
                int(lm[L_BOTTOM].y * h),
            )

            right_bounds = (
                int(lm[R_LEFT].x * w),
                int(lm[R_RIGHT].x * w),
                int(lm[R_TOP].y * h),
                int(lm[R_BOTTOM].y * h),
            )

            gaze_text = get_gaze_direction(
                left_iris, right_iris,
                left_bounds, right_bounds
            )

            cv2.circle(frame, tuple(left_iris), 4, (0, 0, 255), 2)
            cv2.circle(frame, tuple(right_iris), 4, (0, 0, 255), 2)

            cv2.rectangle(frame,
                          (left_bounds[0], left_bounds[2]),
                          (left_bounds[1], left_bounds[3]),
                          (255, 255, 0), 1)

            cv2.rectangle(frame,
                          (right_bounds[0], right_bounds[2]),
                          (right_bounds[1], right_bounds[3]),
                          (255, 255, 0), 1)

        cv2.putText(frame, gaze_text, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2)

        cv2.imshow("Eye Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("✅ Eye Tracker Stopped")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    track_eye()
