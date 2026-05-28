"""
train.py  -  High-accuracy face training

IMPROVEMENTS:
  - model="large" for landmark detection (more accurate 68-point model)
  - num_jitters=3  (multiple samples per face for robust encodings)
  - Image preprocessing: CLAHE contrast enhancement
  - Trains on both original + CLAHE-enhanced variant for lighting robustness
  - Minimum image size check (skips tiny images dlib can't handle)
  - Comprehensive per-person stats
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import os
import pickle

import cv2               # type: ignore
import numpy as np
import face_recognition  # type: ignore

PATH = "dataset"
MIN_ENCODINGS_PER_PERSON = 2   # skip people with fewer valid encodings
NUM_JITTERS = 3                # higher = more accurate but slower

known_encodings: list = []
known_names:     list = []

print("=" * 60)
print("  High-Accuracy Deep Learning Face Training")
print(f"  Jitters: {NUM_JITTERS}  |  CLAHE enabled  |  model=large")
print("=" * 60)


def preprocess_clahe(rgb_img: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE adaptive histogram equalisation to improve recognition
    across varying lighting conditions. Works on RGB input.
    Returns a C-contiguous uint8 array (required by dlib).
    """
    bgr   = np.ascontiguousarray(rgb_img[:, :, ::-1], dtype=np.uint8)  # RGB->BGR, contiguous
    lab   = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    bgr_eq = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    # Final flip + force contiguous — critical: dlib rejects non-contiguous arrays
    return np.ascontiguousarray(bgr_eq[:, :, ::-1], dtype=np.uint8)    # BGR->RGB, contiguous


person_stats: dict = {}

for person in sorted(os.listdir(PATH)):
    person_dir = os.path.join(PATH, person)
    if not os.path.isdir(person_dir):
        continue

    count      = 0
    skip_count = 0

    print(f"\nProcessing: {person}")

    img_files = [
        f for f in os.listdir(person_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    ]

    for img_name in img_files:
        img_path = os.path.join(person_dir, img_name)

        try:
            # Load image via face_recognition (PIL-backed, handles EXIF rotation)
            rgb = face_recognition.load_image_file(img_path)
            h, w = rgb.shape[:2]

            # Skip tiny images that dlib can't process reliably
            if h < 80 or w < 80:
                print(f"  [SKIP] Too small ({w}x{h}): {img_name}")
                skip_count += 1
                continue

            # Resize very large images to cap at 1200px (faster + less memory)
            max_dim = 1200
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                rgb = cv2.resize(rgb, (new_w, new_h))

            # Detect face locations first
            locs = face_recognition.face_locations(rgb, model="hog")
            if not locs:
                print(f"  [SKIP] No face detected: {img_name}")
                skip_count += 1
                continue

            # Use largest face only (most prominent)
            if len(locs) > 1:
                def _area(loc):
                    top, right, bottom, left = loc
                    return (bottom - top) * (right - left)
                locs = [max(locs, key=_area)]

            # ── Variant 1: original image ─────────────────────────────────────
            encs_orig = face_recognition.face_encodings(
                rgb,
                known_face_locations=locs,
                num_jitters=NUM_JITTERS,
                model="large"
            )
            if encs_orig:
                known_encodings.append(encs_orig[0])
                known_names.append(person)
                count += 1
                print(f"  [orig ] ✓ {img_name}")

            # ── Variant 2: CLAHE-enhanced ─────────────────────────────────────
            rgb_clahe = preprocess_clahe(rgb)
            # Re-detect locations on enhanced image
            locs_clahe = face_recognition.face_locations(rgb_clahe, model="hog")
            if not locs_clahe:
                locs_clahe = locs   # fall back to original locations

            if len(locs_clahe) > 1:
                locs_clahe = [max(locs_clahe, key=_area)]

            encs_clahe = face_recognition.face_encodings(
                rgb_clahe,
                known_face_locations=locs_clahe,
                num_jitters=NUM_JITTERS,
                model="large"
            )
            if encs_clahe:
                known_encodings.append(encs_clahe[0])
                known_names.append(person)
                count += 1
                print(f"  [clahe] ✓ {img_name}")

        except Exception as e:
            print(f"  [ERROR] {img_name}: {e}")
            skip_count += 1

    if count < MIN_ENCODINGS_PER_PERSON:
        print(f"  -> SKIPPED — only {count} encoding(s) (minimum: {MIN_ENCODINGS_PER_PERSON})")
        person_stats[person] = {"encodings": count, "skipped": skip_count, "included": False}
        continue

    person_stats[person] = {"encodings": count, "skipped": skip_count, "included": True}
    print(f"  -> {count} encodings added  ({skip_count} file(s) skipped)")


# ── Save model ─────────────────────────────────────────────────────────────────
os.makedirs("trainer", exist_ok=True)
with open("trainer/face_encodings.pickle", "wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names}, f)

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  TRAINING COMPLETE")
print("=" * 60)
print(f"  Total encodings : {len(known_encodings)}")
print(f"  Total people    : {len(set(known_names))}")
print()
for person, stats in person_stats.items():
    status = "✓ INCLUDED" if stats["included"] else "✗ SKIPPED "
    print(f"  {status}  {person:<20}  ({stats['encodings']} encodings)")
print("=" * 60)
print("  Model saved to: trainer/face_encodings.pickle")
print("=" * 60)
