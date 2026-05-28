import cv2  # type: ignore
import pandas as pd  # type: ignore
from datetime import datetime
import time
import pickle
import face_recognition  # type: ignore
import numpy as np
from typing import Set, Dict

ATTENDANCE_FILE = "attendance.csv"

# =====================================
# RESET ATTENDANCE FILE EVERY RUN
# =====================================

attendance = pd.DataFrame(columns=["name", "time"])
attendance.to_csv(ATTENDANCE_FILE, index=False)

# =====================================
# LOAD TRAINED DEEP LEARNING MODEL
# =====================================

try:
    with open("trainer/face_encodings.pickle", "rb") as f:
        data = pickle.load(f)
        known_encodings = data["encodings"]
        known_names     = data["names"]
    print(f"✔ Loaded {len(known_encodings)} face encoding(s).")
except FileNotFoundError:
    print("❌ Face encodings not found — run train.py first.")
    exit(1)

# =====================================
# CAMERA SETUP (try indices 0-2)
# =====================================

cam = None
for i in range(3):
    test = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if test.isOpened():
        cam = test
        print(f"✔ Video capture using camera index {i}")
        break
    else:
        test.release()

if cam is None:
    print("❌ No camera found.")
    exit(1)

# Warm up — discard first frames to avoid black image
for _ in range(10):
    cam.read()

print("🎥 Attendance running for 30 seconds...")

# ── Try to open a display window; run headlessly if it fails ──────────────────
DISPLAY_OK  = False
WINDOW_NAME = "Attendance (30s)"
try:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    DISPLAY_OK = True
    print("🖥️  Display window created.")
except Exception as exc:
    print(f"⚠️  Running headlessly (no display): {exc}")

# =====================================
# TRACKING STATE
# =====================================

marked: Set[str]            = set()
recognition_buffer: Dict[str, int] = {}
start_time          = time.time()
consecutive_failures = 0
MAX_FAILURES        = 30

# =====================================
# FACE DETECTION LOOP
# =====================================

try:
    while True:
        elapsed = time.time() - start_time
        if elapsed >= 30:
            print("⏱️  30 s elapsed — stopping.")
            break

        ret, frame = cam.read()

        if not ret or frame is None:
            consecutive_failures += 1
            if consecutive_failures >= MAX_FAILURES:
                print("❌ Camera stopped responding.")
                break
            time.sleep(0.03)
            continue

        consecutive_failures = 0

        # Downscale for speed
        small  = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_sm = small[:, :, ::-1]

        face_locs = face_recognition.face_locations(rgb_sm)   # type: ignore
        face_encs = face_recognition.face_encodings(rgb_sm, face_locs)  # type: ignore

        for (top, right, bottom, left), face_enc in zip(face_locs, face_encs):
            matches    = face_recognition.compare_faces(known_encodings, face_enc, tolerance=0.55)  # type: ignore
            face_dists = face_recognition.face_distance(known_encodings, face_enc)  # type: ignore
            name       = "Unknown"

            if len(face_dists) > 0:
                best = int(np.argmin(face_dists))  # type: ignore
                if matches[best]:
                    name = known_names[best]  # type: ignore

            if name != "Unknown":
                recognition_buffer[name] = recognition_buffer.get(name, 0) + 1
                if recognition_buffer.get(name, 0) >= 3 and name not in marked:
                    time_now = datetime.now().strftime("%d-%m-%Y %I:%M %p")
                    attendance.loc[len(attendance)] = [name, time_now]  # type: ignore
                    attendance.to_csv(ATTENDANCE_FILE, index=False)
                    marked.add(name)
                    print(f"✔ Marked Present: {name}")

            # Scale back to original size for display
            top *= 4; right *= 4; bottom *= 4; left *= 4
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Overlay timer
        remaining = max(0, 30 - int(elapsed))
        cv2.putText(frame, f"Time left: {remaining}s", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)

        # Show window only if display is available
        if DISPLAY_OK:
            try:
                cv2.imshow(WINDOW_NAME, frame)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    print("🛑 Q pressed — stopping early.")
                    break
            except Exception:
                DISPLAY_OK = False   # lost display mid-run; go headless

finally:
    cam.release()
    if DISPLAY_OK:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    print("📷 Video camera released.")

# =====================================
# EMAIL NOTIFICATION
# =====================================

print("➡ Sending mail notifications...")
try:
    import mail_notify  # type: ignore
    absentee_names = mail_notify.send_mails()
except Exception as e:
    print(f"⚠️  Mail system error (attendance still saved): {e}")
    absentee_names = []

# =====================================
# OUTPUT FOR FLASK POLLING
# =====================================

print("ABSENTEES_START")
print(",".join(absentee_names))
print("ABSENTEES_END")
