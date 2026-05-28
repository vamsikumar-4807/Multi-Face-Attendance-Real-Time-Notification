"""
test_recog.py  -  Diagnostic: does face_recognition work with this camera?

Run:  py -3.11 test_recog.py

This script:
  1. Opens the camera
  2. Every 2 seconds captures a frame
  3. Tries HOG detection + encoding
  4. Prints distances to every known person
  5. Shows whether the match would succeed

Read the output carefully - it tells us exactly where recognition fails.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import face_recognition
import pickle
import numpy as np
import time

TOLERANCE = 0.52

# ── Load model ─────────────────────────────────────────────────────────────────
print("Loading face encodings...")
with open("trainer/face_encodings.pickle", "rb") as f:
    data = pickle.load(f)
known_enc   = data["encodings"]
known_names = data["names"]

people = sorted(set(known_names))
print(f"People in model: {people}")
print(f"Total encodings: {len(known_enc)}")

# ── Open camera ────────────────────────────────────────────────────────────────
print("\nOpening camera...")
cap = None
for idx in range(3):
    test = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if test.isOpened():
        cap = test
        print(f"Camera opened at index {idx}")
        break
    test.release()

if cap is None:
    print("ERROR: No camera found!")
    sys.exit(1)

print("Warming up camera (8 reads)...")
for _ in range(8):
    cap.read()

print(f"\nCamera resolution: {int(cap.get(3))}x{int(cap.get(4))}")
print("\n--- Starting recognition test. Stand in front of camera. ---")
print("Will test every 2 seconds for 30 seconds total.\n")

# ── Haar for reference ─────────────────────────────────────────────────────────
haar = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

start = time.time()
attempt = 0

while time.time() - start < 30:
    time.sleep(2)
    attempt += 1

    ret, frame = cap.read()
    if not ret or frame is None:
        print(f"[{attempt}] Camera read failed")
        continue

    h, w = frame.shape[:2]
    print(f"\n[{attempt}] Frame: {w}x{h}")

    # --- Test 1: HOG at FULL resolution ---
    rgb_full = frame[:, :, ::-1]
    locs_full = face_recognition.face_locations(rgb_full, model="hog",
                                                number_of_times_to_upsample=1)
    print(f"  HOG full-res ({w}x{h}):       {len(locs_full)} face(s) found")

    # --- Test 2: HOG at half resolution ---
    small2 = cv2.resize(frame, (w//2, h//2))
    rgb_half = small2[:, :, ::-1]
    locs_half = face_recognition.face_locations(rgb_half, model="hog",
                                                number_of_times_to_upsample=1)
    print(f"  HOG half-res ({w//2}x{h//2}):  {len(locs_half)} face(s) found")

    # --- Test 3: Haar ---
    gray = cv2.cvtColor(cv2.resize(frame, (w//2, h//2)), cv2.COLOR_BGR2GRAY)
    haar_faces = haar.detectMultiScale(gray, 1.15, 5, minSize=(40,40))
    print(f"  Haar half-res:               {len(haar_faces)} face(s) found")

    # --- Test 4: Encode + match with best available ---
    if locs_full:
        encs = face_recognition.face_encodings(rgb_full, locs_full, num_jitters=1)
    elif locs_half:
        encs = face_recognition.face_encodings(rgb_half, locs_half, num_jitters=1)
    elif len(haar_faces) > 0:
        # Use Haar box as known_face_locations for encoding
        x, y, fw, fh = haar_faces[0]
        # dlib format at half scale: top, right, bottom, left
        loc_half = [(y, x+fw, y+fh, x)]
        encs = face_recognition.face_encodings(rgb_half,
                    known_face_locations=loc_half, num_jitters=1)
        print(f"  -> Using Haar box for encoding")
    else:
        print("  NO FACE DETECTED by any method!")
        print("  -> Make sure you are in front of the camera, well-lit, facing forward.")
        continue

    if not encs:
        print("  face_encodings() returned EMPTY list (landmark detection failed)")
        continue

    # --- Distance to each person ---
    enc = encs[0]
    dists = face_recognition.face_distance(known_enc, enc)

    # Best per person
    best = {}
    for d, name in zip(dists, known_names):
        if name not in best or d < best[name]:
            best[name] = d

    print("  Distances (lower = closer match, threshold = {:.2f}):".format(TOLERANCE))
    for name, dist in sorted(best.items(), key=lambda x: x[1]):
        status = "MATCH" if dist <= TOLERANCE else "no match"
        print(f"    {name:15s}  {dist:.4f}  <- {status}")

cap.release()
print("\n--- Test complete ---")
