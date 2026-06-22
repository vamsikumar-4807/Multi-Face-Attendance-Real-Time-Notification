import os
import sqlite3
import threading

from flask import (Flask, render_template, request, redirect,   # type: ignore
                   session, send_file, Response, jsonify)

# Load .env file if present (for local development)
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    pass

import attendance   # attendance.py  (unified photo + video module)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "vamsi_attendance_secret_2024")

# ─── Database ─────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            first    TEXT,
            last     TEXT,
            email    TEXT UNIQUE,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ─── Photo mail state (separate from video) ───────────────────────────────────
_photo_mail_absentees: list = []
_photo_mail_done: bool = False

def _send_photo_mail_async():
    global _photo_mail_absentees, _photo_mail_done
    try:
        import mail_notify           # type: ignore
        _photo_mail_absentees = mail_notify.send_mails()
        print(f"✉ Photo mail sent. Absentees: {_photo_mail_absentees}")
    except Exception as e:
        print(f"⚠️  Photo mail error: {e}")
        _photo_mail_absentees = []
    _photo_mail_done = True

# ─── Auth ─────────────────────────────────────────────────────────────────────

@app.route("/")
def login():
    return render_template("login.html")

@app.route("/register")
def register():
    return render_template("register.html")

@app.route("/create", methods=["POST"])
def create_account():
    first    = request.form["first"]
    last     = request.form["last"]
    email    = request.form["email"]
    password = request.form["password"]
    conn = sqlite3.connect("users.db")
    c    = conn.cursor()
    try:
        c.execute(
            "INSERT INTO users (first, last, email, password) VALUES (?, ?, ?, ?)",
            (first, last, email, password)
        )
        conn.commit()
        conn.close()
        return redirect("/")
    except Exception:
        conn.close()
        return "Email already exists!"

@app.route("/login", methods=["POST"])
def login_post():
    email    = request.form["email"]
    password = request.form["password"]
    conn = sqlite3.connect("users.db")
    c    = conn.cursor()
    c.execute("SELECT * FROM users WHERE email=? AND password=?", (email, password))
    user = c.fetchone()
    conn.close()
    if user:
        session["user"] = email
        return redirect("/dashboard")
    return "Invalid Email or Password"

# ─── Dashboard ────────────────────────────────────────────────────────────────

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")
    return render_template("dashboard.html")

# ─── Photo Capture ────────────────────────────────────────────────────────────

@app.route("/capture")
def capture_page():
    """Dedicated photo-capture page."""
    global _photo_mail_done, _photo_mail_absentees
    if "user" not in session:
        return redirect("/")
    # Signal any running stream to stop (camera released in its finalizer)
    attendance.request_stop()
    # Wait briefly for camera to release, then prewarm for next session
    attendance.wait_for_camera_free(timeout=3.0)
    # Reset photo mail state for new session
    _photo_mail_done = False
    _photo_mail_absentees = []
    # Pre-open camera in background so it's ready immediately
    attendance.prewarm_camera()
    return render_template("capture.html")

@app.route("/video_feed")
def video_feed():
    """MJPEG stream -- no time limit (photo mode)."""
    attendance.request_stop()
    freed = attendance.wait_for_camera_free(timeout=6.0)
    if not freed:
        print("WARNING: camera lock timeout — forcing release")
        attendance.force_release_lock()
    attendance.reset_stop()
    return Response(
        attendance.gen_frames(duration=None),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control":    "no-cache, no-store, must-revalidate",
            "Pragma":           "no-cache",
            "Expires":          "0",
            "X-Accel-Buffering": "no",   # disables nginx/proxy buffering
        }
    )

@app.route("/stop_photo")
def stop_photo():
    """Stop the photo stream, wait for camera release, send mail, serve CSV."""
    # Signal generator to stop
    attendance.request_stop()
    # Wait up to 4 s for camera to release
    attendance.wait_for_camera_free(timeout=4.0)

    # Kick off mail notifications in background
    threading.Thread(target=_send_photo_mail_async, daemon=True).start()

    if os.path.exists("attendance.csv"):
        return send_file(
            os.path.abspath("attendance.csv"),
            as_attachment=True,
            download_name="Attendance_Report.csv"
        )
    return "Attendance file not found!", 404

@app.route("/photo_mail_status")
def photo_mail_status():
    """Polled by JS to know when photo-mode mail is done."""
    return jsonify({
        "done":      _photo_mail_done,
        "absentees": list(_photo_mail_absentees),
    })

# ─── Video Capture (30 s auto) ────────────────────────────────────────────────

@app.route("/capture_video")
def capture_video_page():
    """Dedicated 30-second video-capture page."""
    if "user" not in session:
        return redirect("/")
    # Signal any running stream to stop (camera released in its finalizer)
    attendance.request_stop()
    # Wait briefly for camera to release, then prewarm for next session
    attendance.wait_for_camera_free(timeout=3.0)
    # Pre-open camera in background so it's ready immediately
    attendance.prewarm_camera()
    return render_template("capture_video.html")

@app.route("/video_feed_30s")
def video_feed_30s():
    """MJPEG stream that auto-stops after 30 s (video mode)."""
    attendance.request_stop()
    freed = attendance.wait_for_camera_free(timeout=6.0)
    if not freed:
        print("WARNING: camera lock timeout — forcing release")
        attendance.force_release_lock()
    attendance.reset_stop()
    return Response(
        attendance.gen_frames(duration=30),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control":    "no-cache, no-store, must-revalidate",
            "Pragma":           "no-cache",
            "Expires":          "0",
            "X-Accel-Buffering": "no",   # disables nginx/proxy buffering
        }
    )

@app.route("/video_status")
def video_status():
    """Polled by JS every 2 s — returns done flag + absentee list."""
    return jsonify({
        "done":      attendance.is_video_done(),
        "absentees": attendance.get_absentees(),
    })

@app.route("/video_download")
def video_download():
    """Serve the attendance CSV after a video session finishes."""
    if os.path.exists("attendance.csv"):
        return send_file(
            os.path.abspath("attendance.csv"),
            as_attachment=True,
            download_name="Attendance_Report.csv"
        )
    return "Attendance file not found!", 404

# ─── Live name feed (polled by JS on both capture pages) ─────────────────────

@app.route("/recognized_names")
def recognized_names():
    return jsonify({"names": attendance.get_recognized_names()})

# ─── Logout ───────────────────────────────────────────────────────────────────

@app.route("/logout")
def logout():
    attendance.request_stop()          # release camera if open
    session.pop("user", None)
    return redirect("/")

# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(
        host="0.0.0.0",
        port=port,
        debug=debug_mode,
        use_reloader=False   # keep globals in ONE process
    )