# 🎯 Intelligent Multi Face-Attendance Real Time Notification System

> A real-time, AI-powered face recognition attendance system with automated email notifications, live video capture, and a Flask web dashboard.

---

## 📌 Overview

This system uses advanced face recognition to automatically detect and identify multiple individuals in real time, mark their attendance, and instantly send email notifications — all through a sleek web interface.

---

## 🚀 Features

- 🔍 **Multi-Face Real-Time Detection** — Detects and identifies multiple faces simultaneously using OpenCV & face_recognition
- ✅ **Automatic Attendance Marking** — Marks attendance upon recognition and logs timestamps
- 📧 **Real-Time Email Notifications** — Sends instant email alerts for attendance events using SMTP
- 📸 **Photo & Video Capture** — Capture face data via webcam for training new individuals
- 🧠 **Model Training Pipeline** — Train the recognition model on newly added faces with one click
- 📊 **Web Dashboard** — Flask-powered dashboard to view, manage, and export attendance records
- 🔐 **User Authentication** — Secure login/register system with SQLite backend

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Core language |
| Flask | Web framework & routing |
| OpenCV (`cv2`) | Real-time video processing & face detection |
| `face_recognition` | Deep learning-based face encoding & matching |
| SQLite | User authentication database |
| SMTP (smtplib) | Email notification system |
| HTML/CSS/JavaScript | Frontend UI & live camera feed |

---

## 📂 Project Structure

```
Intelligent-Multi-Face-Attendance-Real-Time-Notification-System/
│
├── app.py                  # Main Flask application & routing
├── attendance.py           # Core face recognition & attendance logic
├── attendance_30s.py       # Periodic attendance check module
├── capture.py              # Face capture script for dataset creation
├── train.py                # Model training pipeline
├── mail_notify.py          # Email notification handler
├── test_recog.py           # Recognition testing utility
├── verify_encodings.py     # Encoding verification tool
│
├── templates/              # HTML templates (Jinja2)
│   ├── dashboard.html
│   ├── capture.html
│   └── capture_video.html
│
├── static/                 # CSS, JS, and static assets
├── trainer/                # Stores trained face encodings
├── dataset/                # Face image dataset (not tracked in git)
│
├── requirements.txt        # Python dependencies
├── Procfile                # Deployment configuration
└── README.md
```

---

## ▶️ How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/vamsikumar-4807/intelligent-multi-face-attendance-real-time-notification-system.git
cd intelligent-multi-face-attendance-real-time-notification-system
```

### 2. Create & Activate Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Email Notifications
Create a `.env` file and add your SMTP credentials:
```
EMAIL_SENDER=your_email@gmail.com
EMAIL_PASSWORD=your_app_password
```

### 5. Run the Application
```bash
python app.py
```

### 6. Open in Browser
```
http://127.0.0.1:5000
```

---

## 🧑‍🏫 Adding New Students

1. Go to the **Capture** page in the dashboard
2. Enter the student's name and take photos via webcam
3. Navigate to **Train** to retrain the recognition model
4. The student will now be recognized and their attendance marked automatically

---

## 📧 Email Notification Setup

The system uses Gmail SMTP to send real-time attendance alerts. Configure the email-to-name mapping in `mail_notify.py` for each registered individual.

---

## 👨‍💻 Author

**Vamsi Kumar**  
GitHub: [vamsikumar-4807](https://github.com/vamsikumar-4807)

---

## 📜 License

This project is for educational purposes.