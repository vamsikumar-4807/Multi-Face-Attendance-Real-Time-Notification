import smtplib
import pandas as pd
from email.message import EmailMessage
from datetime import date
import os


def send_mails() -> list:
    """
    Compare attendance.csv against students.csv, find absentees,
    and send an email to each one.
    Returns a list of absent student names.
    """
    print("📧 Mail system started...")

    # ── Load data ─────────────────────────────────────────────────────────────
    try:
        students = pd.read_csv("students.csv")
    except FileNotFoundError:
        print("⚠️  students.csv not found — skipping mail.")
        return []

    try:
        attendance = pd.read_csv("attendance.csv")
    except FileNotFoundError:
        print("⚠️  attendance.csv not found — skipping mail.")
        return []

    # Normalise column names to lower-case (defensive)
    students.columns   = [c.strip().lower() for c in students.columns]
    attendance.columns = [c.strip().lower() for c in attendance.columns]

    if "name" not in attendance.columns:
        print("⚠️  attendance.csv has no 'name' column — skipping mail.")
        return []

    # ── Find absentees ────────────────────────────────────────────────────────
    present_names   = set(attendance["name"].str.strip().str.lower().tolist())
    absent_students = students[
        ~students["name"].str.strip().str.lower().isin(present_names)
    ]

    if absent_students.empty:
        print("✅ Everyone is present — no mails to send.")
        return []

    # ── SMTP setup ────────────────────────────────────────────────────────────
    SENDER_EMAIL    = "pydah.attendance.system@gmail.com"
    SENDER_PASSWORD = "wmrv xwrb dnyo btlg"   # Gmail App Password

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587, timeout=20)
        server.ehlo()
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
    except Exception as e:
        print(f"❌ SMTP login failed: {e}")
        return []

    today         = date.today().strftime("%d-%m-%Y")
    absentee_names = []

    for _, row in absent_students.iterrows():
        name  = str(row.get("name",  "Student")).strip()
        email = str(row.get("email", "")).strip()

        if not email or "@" not in email:
            print(f"⚠️  Skipping {name} — invalid/missing email.")
            continue

        msg = EmailMessage()
        msg["From"]    = SENDER_EMAIL
        msg["To"]      = email
        msg["Subject"] = f"Attendance Alert — {today}"

        msg.set_content(f"""\
This is an automated message from Pydah College Attendance System.

Dear {name.capitalize()},

You were marked ABSENT on {today}.

Please ensure your attendance is maintained as per college norms.
Strict action will be taken for repeated absentees.

If this is incorrect, please contact the CSE Department immediately.

Regards,
Pydah College — CSE Department
""")

        try:
            server.send_message(msg)
            print(f"✉  Mail sent → {name} ({email})")
            absentee_names.append(name)
        except Exception as e:
            print(f"⚠️  Failed to mail {name}: {e}")

    try:
        server.quit()
    except Exception:
        pass

    print(f"✅ Mail system finished. Absentees notified: {absentee_names}")
    return absentee_names
