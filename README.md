# 🎓 Face Attendance System

A **real-time face recognition attendance system** built with Python, Flask, OpenCV and `face_recognition`.
Automatically marks attendance, streams live video, and sends **email notifications** to absent students.

---

## 🚀 Features

- 🎥 Live MJPEG webcam stream with face detection & recognition
- ✅ Auto-marks attendance with timestamp to `attendance.csv`
- 📧 Sends email alerts to absent students via Gmail
- 🔐 User auth (register / login / logout) backed by SQLite
- 📥 Download attendance CSV after each session
- 🌐 **Accessible publicly via ngrok** — share a live URL with anyone

---

## ⚙️ Local Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/face-attendance-web.git
cd face-attendance-web
```

### 2. Create a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ `face_recognition` requires `dlib` which needs **CMake + C++ Build Tools**.
> If install fails, run: `pip install cmake` first, then retry.

### 4. Set up environment variables
```bash
copy .env.example .env
```
Edit `.env` and fill in your Gmail App Password.

### 5. Run the app
```bash
python app.py
```
Open [http://localhost:5000](http://localhost:5000)

---

## 🌐 Share a Public URL (ngrok)

> This app uses a **physical webcam**, so it must run on your local machine.
> Use ngrok to expose it as a public HTTPS URL instantly — no server needed.

### Step 1 — Install ngrok
Download from [https://ngrok.com/download](https://ngrok.com/download), unzip, and place `ngrok.exe` in the project folder **or** add to PATH.

Sign up free at [https://ngrok.com](https://ngrok.com) and run:
```bash
ngrok config add-authtoken YOUR_TOKEN_HERE
```

### Step 2 — Launch everything with one click
```
Double-click: run_app.bat
```
This automatically:
1. Activates your virtual environment
2. Starts the Flask app
3. Opens an ngrok tunnel
4. Shows your public URL in the terminal (e.g. `https://abc123.ngrok-free.app`)

### Step 3 — Share the URL
Copy the `Forwarding` URL from the ngrok output and share it with anyone!

---

## 📁 Project Structure

```
face_attendance_web/
├── app.py                  # Flask routes & server
├── attendance.py           # Face recognition engine (multi-threaded)
├── mail_notify.py          # Absent student email notifications
├── train.py                # Train face encodings from dataset/
├── capture.py              # Utility: capture training images
├── students.csv            # Student name + email list
├── trainer/
│   └── face_encodings.pickle  # Trained face model (committed)
├── templates/              # HTML pages
├── static/                 # CSS, JS, images
├── requirements.txt
├── Procfile
├── run_app.bat             # One-click launcher (Windows)
└── .env.example            # Environment variable template
```

---

## 📧 Gmail App Password Setup

1. Go to [myaccount.google.com](https://myaccount.google.com)
2. Security → 2-Step Verification → **App passwords**
3. Create a password for "Mail"
4. Paste it into `.env` as `SENDER_PASSWORD`

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.10+, Flask |
| Face Recognition | `face_recognition` (dlib), OpenCV |
| Database | SQLite |
| Email | smtplib (Gmail SMTP) |
| Public URL | ngrok |
| Production server | gunicorn |

---

## ⚠️ Why Not Render / Heroku / Railway?

This app requires a **physical webcam** — no cloud server has one.
It also uses `face_recognition` (dlib) which exceeds free-tier RAM limits.
**ngrok is the correct and best solution** for this type of application.