import sounddevice as sd
import scipy.io.wavfile as wav
import speech_recognition as sr
import threading
import os
import time

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# -----------------------------
# ✅ ENSURE NLTK DATA
# -----------------------------
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    nltk.download('punkt')

# -----------------------------
# ✅ AUDIO SETTINGS
# -----------------------------
SAMPLE_RATE = 44100
RECORD_SECONDS = 10
TOTAL_SECONDS = 30


# -----------------------------
# ✅ RECORD AUDIO USING SOUNDDEVICE
# -----------------------------
def record_audio(filename):
    print(f"🎙 Recording: {filename} ({RECORD_SECONDS}s)")

    recording = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='int16'
    )
    sd.wait()

    wav.write(filename, SAMPLE_RATE, recording)
    print(f"✅ Saved {filename}")


# -----------------------------
# ✅ CONVERT SPEECH TO TEXT (IMPROVED)
# -----------------------------
def convert_to_text(i):
    if i < 0:
        return

    filename = f"record{i}.wav"
    r = sr.Recognizer()

    if not os.path.exists(filename):
        return

    with sr.AudioFile(filename) as source:
        r.adjust_for_ambient_noise(source, duration=1)
        r.energy_threshold = 300
        audio = r.listen(source)

    try:
        text = r.recognize_google(audio)
        print("📝 Recognized:", text)

        with open("test.txt", "a", encoding="utf-8") as f:
            f.write(text + " ")

        os.remove(filename)

    except sr.UnknownValueError:
        print("⚠️ Could not understand audio")
    except sr.RequestError as e:
        print("❌ Speech API Error:", e)


# -----------------------------
# ✅ MAIN RECORDING LOOP
# -----------------------------
total_chunks = TOTAL_SECONDS // RECORD_SECONDS

for i in range(total_chunks):
    t1 = threading.Thread(target=record_audio, args=(f"record{i}.wav",))
    t2 = threading.Thread(target=convert_to_text, args=(i - 1,))

    t1.start()
    t2.start()

    t1.join()
    t2.join()

# ✅ FINAL CONVERSION FOR LAST FILE
convert_to_text(total_chunks - 1)

print("✅ Voice recording and conversion finished.")


# -----------------------------
# ✅ PROCESS STUDENT SPEECH (CRASH-PROOF)
# -----------------------------
if not os.path.exists("test.txt"):
    print("⚠️ No speech detected at all. Creating empty test.txt")
    with open("test.txt", "w", encoding="utf-8") as f:
        f.write("")

with open("test.txt", "r", encoding="utf-8") as f:
    student_data = f.read()

stop_words = set(stopwords.words('english'))
word_tokens = word_tokenize(student_data)

filtered_sentence = [w for w in word_tokens if w.lower() not in stop_words]

with open("final.txt", "w", encoding="utf-8") as f:
    for word in filtered_sentence:
        f.write(word + " ")

print("✅ Student speech processed and saved to final.txt")


# -----------------------------
# ✅ PROCESS QUESTION PAPER (CRASH-PROOF)
# -----------------------------
if not os.path.exists("paper.txt"):
    print("❌ ERROR: paper.txt not found! Create it in the same folder.")
    exit()

with open("paper.txt", "r", encoding="utf-8") as f:
    paper_data = f.read()

paper_tokens = word_tokenize(paper_data)
filtered_questions = [w for w in paper_tokens if w.lower() not in stop_words]


# -----------------------------
# ✅ DETECT COMMON WORDS (CHEATING CHECK)
# -----------------------------
def common_member(a, b):
    return list(set(a).intersection(set(b)))


comm = common_member(filtered_questions, filtered_sentence)

print("⚠️ Number of common elements:", len(comm))
print("⚠️ Common Words:", comm)

# ✅ SIMPLE CHEATING RULE
if len(comm) > 5:
    print("🚨 ALERT: Possible cheating detected via speech!")
else:
    print("✅ No suspicious speech detected.")
