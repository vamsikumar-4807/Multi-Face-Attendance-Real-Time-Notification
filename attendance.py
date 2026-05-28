"""
attendance.py  -  Face attendance — smooth 30fps stream

ARCHITECTURE (lag-free design):
  ┌──────────────────────────────────────────────────────────┐
  │ Thread 1: CameraReader                                   │
  │   Reads from the camera at full speed (~30fps).         │
  │   Stores ONLY the latest frame. Drains OS buffer.       │
  ├──────────────────────────────────────────────────────────┤
  │ Thread 2: DetectionThread                                │
  │   Independently runs Haar cascade every 50 ms.          │
  │   Stores last-known face bounding boxes.                 │
  ├──────────────────────────────────────────────────────────┤
  │ Thread 3: RecogWorker                                    │
  │   Encodes face crops with face_recognition every 350ms. │
  │   Updates the name cache.                               │
  ├──────────────────────────────────────────────────────────┤
  │ Main (gen_frames generator):                             │
  │   1. Get latest frame  ← instant (no camera wait)       │
  │   2. Overlay boxes     ← instant (from DetectionThread) │
  │   3. JPEG encode + yield ← runs at full 30fps           │
  └──────────────────────────────────────────────────────────┘

Result: video is as smooth as a normal webcam app.
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import cv2                  # type: ignore
import numpy as np
import pandas as pd
from datetime import datetime
import pickle
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

import face_recognition      # type: ignore

ATTENDANCE_FILE = "attendance.csv"

# ── Recognition tuning ────────────────────────────────────────────────────────
TOLERANCE    = 0.42
CONFIRM_HITS = 5

# ── Session globals ────────────────────────────────────────────────────────────
_cam_lock = threading.Lock()
_cam_free  = threading.Event()
_cam_free.set()

_stop_flag        = False
_video_done       = False
_recognized_names: List[str] = []
_absentees:        List[str] = []

# ── Pre-warmed camera ─────────────────────────────────────────────────────────
_prewarm_cap:    Optional["cv2.VideoCapture"] = None
_prewarm_ready   = threading.Event()
_prewarm_lock    = threading.Lock()
_prewarm_started = False


# ── Public API ─────────────────────────────────────────────────────────────────

def request_stop():
    global _stop_flag; _stop_flag = True

def reset_stop():
    global _stop_flag; _stop_flag = False

def wait_for_camera_free(timeout: float = 3.0) -> bool:
    return _cam_free.wait(timeout=timeout)

def force_release_lock():
    global _stop_flag
    _stop_flag = False
    acquired = _cam_lock.acquire(blocking=False)
    if not acquired:
        try: _cam_lock.release()
        except RuntimeError: pass
    else:
        _cam_lock.release()
    _cam_free.set()
    print("[Safety] Camera lock force-released")

def is_video_done()        -> bool:        return _video_done
def get_recognized_names() -> List[str]:   return list(_recognized_names)
def get_absentees()        -> List[str]:   return list(_absentees)


# ── Pre-warm API ───────────────────────────────────────────────────────────────

def prewarm_camera():
    global _prewarm_started
    with _prewarm_lock:
        if _prewarm_started:
            return
        _prewarm_started = True
    _prewarm_ready.clear()
    threading.Thread(target=_prewarm_worker, daemon=True).start()

def _prewarm_worker():
    global _prewarm_cap, _prewarm_started
    try:
        cap = _open_camera()
        with _prewarm_lock:
            _prewarm_cap = cap
    except Exception as e:
        print(f"[Prewarm] {e}")
        with _prewarm_lock:
            _prewarm_cap = None
    finally:
        _prewarm_ready.set()

def _take_prewarm_cap() -> Optional["cv2.VideoCapture"]:
    global _prewarm_cap, _prewarm_started
    with _prewarm_lock:
        cap = _prewarm_cap
        _prewarm_cap     = None
        _prewarm_started = False
    return cap


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _err_frame(msg: str) -> bytes:
    img = np.full((240, 640, 3), (20, 20, 40), dtype=np.uint8)
    cv2.putText(img, msg, (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 200, 255), 2, cv2.LINE_AA)
    _, buf = cv2.imencode(".jpg", img)
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

def _load_encodings():
    with open("trainer/face_encodings.pickle", "rb") as fh:
        d = pickle.load(fh)
    return d["encodings"], d["names"]

def _match_name(enc, known_enc: list, known_names: list) -> str:
    if not known_enc:
        return ""
    dists = face_recognition.face_distance(known_enc, enc)
    best_per: Dict[str, float] = {}
    for dist, name in zip(dists, known_names):
        if name not in best_per or dist < best_per[name]:
            best_per[name] = dist
    if not best_per:
        return ""
    best_name = min(best_per, key=best_per.__getitem__)  # type: ignore
    best_dist = best_per[best_name]
    print(f"  [Match] {best_name}  dist={best_dist:.4f}  thr={TOLERANCE}")
    if best_dist > TOLERANCE:
        return ""
    sorted_dists = sorted(best_per.values())
    if len(sorted_dists) > 1 and (sorted_dists[1] - best_dist) < 0.08:
        print("  [Match] AMBIGUOUS — rejected")
        return ""
    return best_name


# ─────────────────────────────────────────────────────────────────────────────
# Thread 1 — CameraReader
# Reads camera at full hardware speed, stores ONLY the latest frame.
# Main generator calls get_frame() — always gets the freshest frame instantly.
# ─────────────────────────────────────────────────────────────────────────────

class CameraReader:
    def __init__(self, cap: "cv2.VideoCapture"):
        self._cap   = cap
        self._frame: Optional[np.ndarray] = None
        self._lock  = threading.Lock()
        self._alive = True
        self._fail  = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self._alive:
            ret, frm = self._cap.read()
            if ret and frm is not None:
                with self._lock:
                    self._frame = frm
                    self._fail  = 0
            else:
                self._fail += 1
                if self._fail > 200:
                    print("[CameraReader] Too many failures"); self._alive = False
                time.sleep(0.005)

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def is_alive(self) -> bool:
        return self._alive

    def stop(self):
        self._alive = False


# ─────────────────────────────────────────────────────────────────────────────
# Thread 2 — DetectionThread
# Runs Haar cascade every DETECT_INTERVAL seconds on the latest frame.
# Never blocks the main generator. Stores last-known face boxes.
# ─────────────────────────────────────────────────────────────────────────────

_HAAR = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # type: ignore
)

DETECT_INTERVAL = 0.05   # run Haar every 50ms → up to 20 detections/sec


class DetectionThread:
    def __init__(self, reader: CameraReader):
        self._reader = reader
        self._boxes: List[Tuple[int, int, int, int]] = []  # (x1,y1,x2,y2)
        self._crops: List[Tuple[np.ndarray, int, int]] = []
        self._box_lock  = threading.Lock()
        self._crop_lock = threading.Lock()
        self._alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self._alive:
            t0 = time.time()
            frame = self._reader.get_frame()
            if frame is not None:
                self._detect(frame)
            elapsed = time.time() - t0
            sleep   = max(0.0, DETECT_INTERVAL - elapsed)
            time.sleep(sleep)

    def _detect(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        sm   = cv2.resize(frame, (w // 2, h // 2))
        gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        raw = _HAAR.detectMultiScale(
            gray_eq,
            scaleFactor=1.15,
            minNeighbors=7,
            minSize=(55, 55),
            maxSize=(400, 400),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        boxes: List[Tuple[int, int, int, int]] = []
        crops: List[Tuple[np.ndarray, int, int]] = []

        if len(raw) > 0:
            for (hx, hy, hw, hh) in raw:
                ar = hw / max(hh, 1)
                if not (0.65 <= ar <= 1.5):
                    continue

                x1 = hx * 2;  y1 = hy * 2
                x2 = (hx + hw) * 2;  y2 = (hy + hh) * 2
                cx = (x1 + x2) // 2;  cy = (y1 + y2) // 2

                mw  = int((x2 - x1) * 0.20)
                mh  = int((y2 - y1) * 0.20)
                rx1 = max(0, x1 - mw);  ry1 = max(0, y1 - mh)
                rx2 = min(w, x2 + mw);  ry2 = min(h, y2 + mh)

                crop = frame[ry1:ry2, rx1:rx2]
                if crop.size == 0:
                    continue
                crop_rgb = np.ascontiguousarray(crop[:, :, ::-1], dtype=np.uint8)
                boxes.append((x1, y1, x2, y2))
                crops.append((crop_rgb, cx, cy))

        with self._box_lock:
            self._boxes = boxes
        with self._crop_lock:
            self._crops = crops

    def get_boxes(self) -> List[Tuple[int, int, int, int]]:
        with self._box_lock:
            return list(self._boxes)

    def get_crops(self) -> List[Tuple[np.ndarray, int, int]]:
        with self._crop_lock:
            return list(self._crops)

    def stop(self):
        self._alive = False


# ─────────────────────────────────────────────────────────────────────────────
# Thread 3 — RecogWorker
# Encodes crops and updates name label cache.
# ─────────────────────────────────────────────────────────────────────────────

class _RecogWorker:
    CROP_SIZE = 200
    INTERVAL  = 0.35

    def __init__(self, known_enc, known_names, cache: "_LabelCache", on_mark):
        self._enc     = known_enc
        self._names   = known_names
        self._cache   = cache
        self._on_mark = on_mark
        self._hits:   Dict[str, int] = {}
        self._alive   = True
        self._pending: List[Tuple[np.ndarray, int, int]] = []
        self._lk      = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, crops):
        with self._lk:
            self._pending = crops   # replace — keep only latest

    def _loop(self):
        while self._alive:
            time.sleep(self.INTERVAL)
            if not self._alive: break
            with self._lk:
                crops = list(self._pending)
            if not crops: continue

            seen: Set[str] = set()
            for crop_rgb, cx, cy in crops:
                try:
                    cs = self.CROP_SIZE
                    resized = cv2.resize(crop_rgb, (cs, cs))
                    img     = np.ascontiguousarray(resized, dtype=np.uint8)

                    # CLAHE contrast enhancement
                    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                    cl  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
                    lab[:, :, 0] = cl.apply(lab[:, :, 0])
                    enh = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                    img = np.ascontiguousarray(enh, dtype=np.uint8)

                    loc  = [(0, cs, cs, 0)]
                    encs = face_recognition.face_encodings(
                        img, known_face_locations=loc,
                        num_jitters=1, model="large"
                    )
                    if not encs:
                        self._cache.put(cx, cy, "__unknown__"); continue

                    name  = _match_name(encs[0], self._enc, self._names)
                    label = name if name else "__unknown__"
                    self._cache.put(cx, cy, label)

                    if name:
                        seen.add(name)
                        self._hits[name] = self._hits.get(name, 0) + 1
                        if self._hits[name] >= CONFIRM_HITS:
                            self._on_mark(name)
                except Exception as e:
                    print(f"  [Recog] {e}")

            for n in list(self._hits):
                if n not in seen: del self._hits[n]

    def stop(self):
        self._alive = False


# ─────────────────────────────────────────────────────────────────────────────
# Label Cache
# ─────────────────────────────────────────────────────────────────────────────

class _LabelCache:
    TTL      = 3.0
    MAX_DIST = 150

    def __init__(self):
        self._e: Dict[int, Tuple[int, int, str, float]] = {}
        self._n = 0
        self._lk = threading.Lock()

    def put(self, cx: int, cy: int, name: str):
        now = time.time()
        with self._lk:
            for k, (nx, ny, _, _t) in self._e.items():
                if ((cx-nx)**2 + (cy-ny)**2)**0.5 < self.MAX_DIST:
                    self._e[k] = (cx, cy, name, now); return
            self._e[self._n] = (cx, cy, name, now); self._n += 1

    def get(self, cx: int, cy: int) -> str:
        now, best, bd = time.time(), "", self.MAX_DIST + 1
        with self._lk:
            dead = []
            for k, (nx, ny, name, ts) in self._e.items():
                if now - ts > self.TTL: dead.append(k); continue
                d = ((cx-nx)**2 + (cy-ny)**2)**0.5
                if d < bd: bd, best = d, name
            for k in dead: del self._e[k]
        return best


# ─────────────────────────────────────────────────────────────────────────────
# Box drawing
# ─────────────────────────────────────────────────────────────────────────────

def _draw_box(frame, x1, y1, x2, y2, label):
    if label and label != "__unknown__":
        color = (0, 200, 60);  text = label.replace("_", " ").title()
    elif label == "__unknown__":
        color = (0, 0, 220);   text = "Unknown"
    else:
        color = (0, 180, 255); text = "Scanning..."

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    pad = 6
    by1 = max(0, y1 - th - pad * 2);  by2 = y1 if by1 > 0 else y1 + th + pad * 2
    cv2.rectangle(frame, (x1, by1), (x1 + tw + pad*2, by2), color, cv2.FILLED)
    cv2.putText(frame, text, (x1 + pad, by2 - pad),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)


def _send_mail():
    global _absentees
    try:
        import mail_notify  # type: ignore
        _absentees = mail_notify.send_mails()
    except Exception as e:
        print(f"[Mail] {e}"); _absentees = []


# ─────────────────────────────────────────────────────────────────────────────
# Camera open
# ─────────────────────────────────────────────────────────────────────────────

def _open_camera() -> Optional["cv2.VideoCapture"]:
    backends = [(cv2.CAP_DSHOW, [0, 1, 2]), (cv2.CAP_ANY, [0, 1])]
    for backend, indices in backends:
        for idx in indices:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release(); continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                print(f"[Camera] Opened idx={idx}")
                for _ in range(3): cap.read()   # flush garbage
                ok, frm = cap.read()
                if ok and frm is not None:
                    print(f"[Camera] {int(cap.get(3))}x{int(cap.get(4))}")
                    return cap
                cap.release()
            except Exception as e:
                print(f"[Camera] idx={idx}: {e}")
    print("[Camera] All attempts failed"); return None


# ─────────────────────────────────────────────────────────────────────────────
# MJPEG Generator  — ZERO processing per frame; runs at full 30fps
# ─────────────────────────────────────────────────────────────────────────────

def gen_frames(duration: Optional[float] = None):
    global _stop_flag, _recognized_names, _video_done, _absentees

    if not _cam_lock.acquire(blocking=True, timeout=8.0):
        yield _err_frame("Camera busy - please wait"); return

    _cam_free.clear()
    _stop_flag        = False
    _recognized_names = []
    _absentees        = []
    if duration is not None:
        _video_done = False

    cap:       Optional["cv2.VideoCapture"] = None
    reader:    Optional[CameraReader]       = None
    detector:  Optional[DetectionThread]    = None
    worker:    Optional[_RecogWorker]       = None
    done_naturally = False
    marked:   Set[str] = set()
    att_df = pd.DataFrame(columns=["name", "time"])
    cache  = _LabelCache()

    def on_mark(name: str):
        if name in marked: return
        att_df.loc[len(att_df)] = [name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
        att_df.to_csv(ATTENDANCE_FILE, index=False)
        marked.add(name)
        if name not in _recognized_names: _recognized_names.append(name)
        print(f"[Attendance] MARKED: {name}")

    try:
        # Load encodings
        try:
            known_enc, known_names = _load_encodings()
            print(f"[Model] {len(known_enc)} encodings  people={sorted(set(known_names))}")
        except FileNotFoundError:
            yield _err_frame("Model not found - run train.py first"); return

        pd.DataFrame(columns=["name", "time"]).to_csv(ATTENDANCE_FILE, index=False)

        # Fast startup with pre-warmed camera
        print("[Stream] Waiting for pre-warmed camera...")
        if _prewarm_ready.wait(timeout=5.0):
            cap = _take_prewarm_cap()
            if cap: print("[Stream] Pre-warmed camera ✓")

        if cap is None:
            print("[Stream] Opening camera now...")
            cap = _open_camera()

        if cap is None:
            yield _err_frame("No camera found - check connection"); return

        # Start the three background threads
        reader   = CameraReader(cap)
        detector = DetectionThread(reader)
        worker   = _RecogWorker(known_enc, known_names, cache, on_mark)

        # Wait for the very first frame
        t_wait = time.time()
        while time.time() - t_wait < 3.0:
            if reader.get_frame() is not None: break
            time.sleep(0.02)

        start = time.time()

        # ── MAIN LOOP — no processing here, just overlay + encode ─────────────
        while not _stop_flag:
            now = time.time()
            if duration is not None and now - start >= duration:
                done_naturally = True
                print(f"[Timer] {duration}s done"); break

            # Instant — just returns the latest cached frame
            frame = reader.get_frame()
            if frame is None:
                time.sleep(0.005); continue

            if not reader.is_alive():
                yield _err_frame("Camera stopped responding"); break

            # Get face boxes from DetectionThread (non-blocking, uses last result)
            boxes = detector.get_boxes()
            crops = detector.get_crops()

            # Feed recognition worker
            if crops:
                worker.submit(crops)

            # Draw boxes (using cached name labels)
            for (x1, y1, x2, y2) in boxes:
                cx = (x1 + x2) // 2;  cy = (y1 + y2) // 2
                _draw_box(frame, x1, y1, x2, y2, cache.get(cx, cy))

            # Encode frame — quality 75 gives excellent visual at low latency
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                       + jpg.tobytes() + b"\r\n")

    except GeneratorExit:
        print("[Stream] Client disconnected")
    except Exception as e:
        print(f"[gen_frames] {e}")
        try: yield _err_frame(f"Error: {e}")
        except Exception: pass

    finally:
        if worker:   worker.stop()
        if detector: detector.stop()
        if reader:   reader.stop()
        if cap:      cap.release(); print("[Camera] Released")
        _cam_free.set()
        _cam_lock.release()

        if duration is not None and done_naturally:
            _video_done = True
            threading.Thread(target=_send_mail, daemon=True).start()
