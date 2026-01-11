from fastapi import FastAPI
import threading

from eye_tracker import track_eye
from head_pose_estimation import detect_head_pose
from mouth_opening_detector import mouth_opening_detector
from person_and_phone import detect_phone_and_person

app = FastAPI(title="AI Proctoring System")


# -------------------------
# ✅ HEALTH CHECK ROUTE
# -------------------------
@app.get("/")
def root():
    return {
        "status": "✅ AI Proctoring API is running",
        "modules": [
            "Eye Tracking",
            "Head Pose",
            "Mouth Detection",
            "Person & Phone Detection"
        ]
    }


# -------------------------
# ✅ SAFE THREAD WRAPPER
# -------------------------
def safe_thread(func, video_url=None):
    try:
        # ✅ Disable GUI windows when running from API
        if video_url is not None:
            func(video_url, show_window=False)
        else:
            func(show_window=False)
    except Exception as e:
        print(f"\n❌ Error in {func.__name__}:\n", e)


# -------------------------
# ✅ INDIVIDUAL MODULE APIs
# -------------------------

@app.get("/eye")
def run_eye(video_url: str = None):
    threading.Thread(target=safe_thread, args=(track_eye, video_url)).start()
    return {"status": "✅ Eye tracking started"}


@app.get("/head")
def run_head(video_url: str = None):
    threading.Thread(target=safe_thread, args=(detect_head_pose, video_url)).start()
    return {"status": "✅ Head pose started"}


@app.get("/mouth")
def run_mouth(video_url: str = None):
    threading.Thread(target=safe_thread, args=(mouth_opening_detector, video_url)).start()
    return {"status": "✅ Mouth tracking started"}


@app.get("/phone")
def run_phone(video_url: str = None):
    threading.Thread(target=safe_thread, args=(detect_phone_and_person, video_url)).start()
    return {"status": "✅ Phone & Person detection started"}


# -------------------------
# ✅ FULL PROCTORING MODE
# -------------------------

@app.get("/analyze_all")
def start_full_proctoring(video_url: str = None):

    threading.Thread(target=safe_thread, args=(track_eye, video_url)).start()
    threading.Thread(target=safe_thread, args=(detect_head_pose, video_url)).start()
    threading.Thread(target=safe_thread, args=(mouth_opening_detector, video_url)).start()
    threading.Thread(target=safe_thread, args=(detect_phone_and_person, video_url)).start()

    return {
        "status": "✅ Full AI Proctoring Started",
        "active_modules": [
            "Eye Tracking",
            "Head Pose Estimation",
            "Mouth Opening Detection",
            "Phone & Person Detection"
        ]
    }
