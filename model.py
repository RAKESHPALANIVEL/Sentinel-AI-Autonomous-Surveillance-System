# app.py
import streamlit as st
import cv2
import numpy as np
import os
import tempfile
import time
from datetime import datetime
from collections import deque
import pandas as pd
import threading
import base64
import io

# Optional heavy imports (graceful fallback)
try:
    from tensorflow.keras.models import load_model
except Exception:
    load_model = None

try:
    import librosa
except Exception:
    librosa = None

try:
    from moviepy.editor import VideoFileClip
except Exception:
    VideoFileClip = None

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    import requests
except Exception:
    requests = None

try:
    from fpdf import FPDF
except Exception:
    FPDF = None

try:
    import qrcode
except Exception:
    qrcode = None

try:
    import plotly.express as px
except Exception:
    px = None

try:
    import folium
    from streamlit_folium import st_folium
except Exception:
    folium = None
    st_folium = None

try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    import pygame
    pygame.init()
except Exception:
    pygame = None

# ========================
# Config / Paths
# ========================
IMG_SIZE = 64
FRAMES_PER_VIDEO = 30
LABELS = ["Non-Violence", "Violence"]
DETECTION_CONF_THRESHOLD = 0.6
FUSED_THRESHOLD = 0.6

SAVE_DIR = "detections"
REPORTS_DIR = "reports"
EVENT_LOG = "event_log.csv"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ========================
# MODEL LOADING (cached)
# ========================
@st.cache_resource
def load_cnn_lstm_model(path="violence_detection_model.keras"):
    if load_model is None:
        return None
    if not os.path.exists(path):
        return None
    return load_model(path, compile=False)

model = load_cnn_lstm_model()

# ========================
# UTIL: TTS (pyttsx3) - threaded
# ========================
def speak_async(message):
    """Speak in background using pyttsx3 (if available)."""
    if pyttsx3 is None:
        print("[TTS unavailable]", message)
        return
    def _speak():
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 160)
            engine.say(message)
            engine.runAndWait()
        except Exception as e:
            print("[TTS error]", e)
    threading.Thread(target=_speak, daemon=True).start()

# optional siren playback
def play_siren(path=None):
    if pygame is None:
        return
    try:
        if path and os.path.exists(path):
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
        else:
            # if no file provided, skip
            pass
    except Exception as e:
        print("Siren error:", e)

# ========================
# HELPERS: Preprocess / Predict
# ========================
def preprocess_frames(frames, img_size=IMG_SIZE, max_frames=FRAMES_PER_VIDEO):
    frames_proc = [cv2.resize(f, (img_size, img_size)) for f in frames]
    frames_proc = np.array(frames_proc) / 255.0
    if len(frames_proc) < max_frames:
        pad_len = max_frames - len(frames_proc)
        frames_proc = np.concatenate([frames_proc, np.zeros((pad_len, img_size, img_size, 3))])
    else:
        frames_proc = frames_proc[:max_frames]
    return np.expand_dims(frames_proc, axis=0)

def predict_from_frames(frames):
    if model is None:
        # fallback random low-confidence non-violence
        return "Non-Violence", 0.2
    x = preprocess_frames(frames)
    pred = model.predict(x, verbose=0)[0]
    if pred.shape[0] == 1:
        prob = float(pred[0])
        label = LABELS[int(prob > 0.5)]
        conf = prob if prob > 0.5 else 1 - prob
    else:
        idx = int(np.argmax(pred))
        label = LABELS[idx]
        conf = float(np.max(pred))
    return label, conf

def sample_frames(frames, k=FRAMES_PER_VIDEO):
    n = len(frames)
    if n == 0:
        return []
    if n <= k:
        return frames + [frames[-1]] * (k - n)
    idxs = np.linspace(0, n - 1, k).astype(int)
    return [frames[i] for i in idxs]

# ========================
# AUDIO: extract + heuristic analyze
# ========================
def extract_audio_from_video(video_path, out_audio_path):
    if VideoFileClip is None:
        return None
    clip = VideoFileClip(video_path)
    if clip.audio is None:
        return None
    clip.audio.write_audiofile(out_audio_path, verbose=False, logger=None)
    return out_audio_path

def analyze_audio_heuristic(audio_path):
    if librosa is None:
        return 0.0
    try:
        y, sr = librosa.load(audio_path, sr=None)
        rmse = librosa.feature.rms(y=y).mean()
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
        zcr = librosa.feature.zero_crossing_rate(y).mean()
        rmse_score = min(1.0, rmse / 0.02)
        centroid_score = min(1.0, centroid / 3000.0)
        zcr_score = min(1.0, zcr / 0.1)
        score = (0.6 * rmse_score) + (0.3 * centroid_score) + (0.1 * zcr_score)
        return float(np.clip(score, 0.0, 1.0))
    except Exception as e:
        print("Audio analysis error:", e)
        return 0.0

# ========================
# EMOTION & OBJECT (placeholders - replace with real models)
# ========================
def detect_emotion_score(frames):
    """
    Placeholder: return 0..1 anger/hostility estimate.
    Replace with DeepFace or similar for real emotion detection.
    """
    # naive heuristic: return small random / deterministic value
    return 0.0

def detect_weapon_score(frames):
    """
    Placeholder: object detection to find weapons (YOLOv8/YOLOv5).
    Return 0..1 probability weapon present.
    """
    return 0.0

# ========================
# SAVE ARTIFACTS / LOGGING / PDF + QR
# ========================
def save_detection_artifacts(frames, image_prefix="capture"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = os.path.join(SAVE_DIR, f"{image_prefix}_{ts}.jpg")
    mid = frames[len(frames)//2]
    cv2.imwrite(img_path, cv2.cvtColor(mid, cv2.COLOR_RGB2BGR))
    clip_path = os.path.join(SAVE_DIR, f"{image_prefix}_{ts}.mp4")
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(clip_path, fourcc, 10.0, (w, h))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()
    return img_path, clip_path

def log_event_row(row: dict):
    df = pd.DataFrame([row])
    if not os.path.exists(EVENT_LOG):
        df.to_csv(EVENT_LOG, index=False)
    else:
        df.to_csv(EVENT_LOG, mode='a', header=False, index=False)

def create_pdf_report(event_row, image_path, out_pdf_path):
    if FPDF is None:
        raise RuntimeError("fpdf not installed")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 10, "AI Violence Detection Report", ln=True, align='C')
    pdf.ln(5)
    for k,v in event_row.items():
        pdf.set_font("Arial", size=10)
        pdf.cell(0, 8, f"{k}: {v}", ln=True)
    pdf.ln(5)
    try:
        pdf.image(image_path, x=10, w=180)
    except Exception:
        pdf.cell(0, 8, "[Image not embedded]", ln=True)
    # QR linking to clip if available
    if qrcode is not None and event_row.get("clip_path"):
        qr_img = qrcode.make(event_row["clip_path"])
        qr_path = os.path.join(REPORTS_DIR, "qr_temp.png")
        qr_img.save(qr_path)
        try:
            pdf.image(qr_path, x=80, w=50)
        except Exception:
            pass
        try:
            os.remove(qr_path)
        except Exception:
            pass
    pdf.output(out_pdf_path)
    return out_pdf_path

# ========================
# NOTIFICATIONS: Email + Telegram (NO SMS)
# ========================
def send_email_alert(smtp_server, smtp_port, smtp_user, smtp_password, recipient, subject, body, attachments=[]):
    import smtplib
    from email.message import EmailMessage
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = smtp_user
    msg['To'] = recipient
    msg.set_content(body)
    for p in attachments:
        try:
            with open(p, 'rb') as f:
                data = f.read()
                msg.add_attachment(data, maintype='application', subtype='octet-stream', filename=os.path.basename(p))
        except Exception as e:
            print("Attach fail:", e)
    try:
        with smtplib.SMTP_SSL(smtp_server, smtp_port) as server:
            server.login(smtp_user, smtp_password)
            server.send_message(msg)
        return True
    except Exception as e:
        print("Email send failed:", e)
        return False

def send_telegram_alert(bot_token, chat_id, message, photo_path=None):
    if requests is None:
        return False
    try:
        if photo_path:
            url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
            with open(photo_path, 'rb') as img:
                resp = requests.post(url, data={"chat_id": chat_id, "caption": message}, files={"photo": img})
        else:
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            resp = requests.post(url, data={"chat_id": chat_id, "text": message})
        return resp.status_code == 200
    except Exception as e:
        print("Telegram error:", e)
        return False

# ========================
# VOICE ASSISTANT (basic)
# ========================
def listen_command(timeout=3, phrase_time_limit=4):
    if sr is None:
        return None
    r = sr.Recognizer()
    with sr.Microphone() as source:
        try:
            audio = r.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            cmd = r.recognize_google(audio)
            return cmd.lower()
        except Exception:
            return None

# ========================
# UI: Streamlit App
# ========================
st.set_page_config(page_title="AI-Based Real-Time Anomalous Activity Detection System", layout="wide")
st.title("AI-Based Real-Time Anomalous Activity Detection System")
st.markdown("Real-time multi-sensor fusion, map, analytics, TTS assistant, PDF reports with QR, email & telegram alerts. (SMS removed)")

# Sidebar: settings
with st.sidebar:
    st.header("Settings / Notifications")
    cam_location = st.text_input("Camera label / location", value="Cam-1")
    enable_email = st.checkbox("Enable Email Alerts")
    smtp_server = st.text_input("SMTP Server", value="smtp.gmail.com")
    smtp_port = st.number_input("SMTP Port", value=465)
    smtp_user = st.text_input("SMTP User (sender)")
    smtp_password = st.text_input("SMTP Password", type="password")
    email_recipient = st.text_input("Recipient Email")
    enable_telegram = st.checkbox("Enable Telegram Alerts")
    telegram_token = st.text_input("Telegram Bot Token")
    telegram_chat = st.text_input("Telegram Chat ID")
    enable_pdf = st.checkbox("Enable PDF Reports", value=True)
    enable_tts = st.checkbox("Enable TTS Voice Alerts", value=True)
    enable_siren = st.checkbox("Enable Siren Sound on Alert", value=False)
    siren_file = st.text_input("Siren file path (optional)", value="")
    st.markdown("---")
    st.markdown("Advanced features:")
    enable_emotion = st.checkbox("Enable Emotion Detection (placeholder)", value=False)
    enable_weapon = st.checkbox("Enable Weapon/Object Detection (placeholder)", value=False)
    show_map = st.checkbox("Show Surveillance Map", value=True)
    show_analytics = st.checkbox("Show Analytics Dashboard", value=True)
    st.markdown("---")
    # Admin/Expo controls
    st.markdown("Demo Controls:")
    demo_trigger = st.button("Trigger Demo Alert (simulate)")

# small CSS for alert
st.markdown("""
    <style>
    .alert-box {background: linear-gradient(90deg,#ff1a1a,#ff6666); color: white; padding:14px; border-radius:10px; text-align:center; font-weight:bold;}
    </style>
""", unsafe_allow_html=True)

mode = st.radio("Mode", ["🎥 Real-Time Webcam", "📸 Image Upload", "🎬 Video Upload", "📊 Analytics / Reports"], index=0)

# Load event log for dashboard
def load_event_log():
    if os.path.exists(EVENT_LOG):
        try:
            return pd.read_csv(EVENT_LOG, on_bad_lines='skip', engine='python')
        except Exception:
            return pd.DataFrame(columns=["timestamp","camera","label","video_conf","audio_score","emotion_score","weapon_score","fused_score","image_path","clip_path"])
    else:
        return pd.DataFrame(columns=["timestamp","camera","label","video_conf","audio_score","emotion_score","weapon_score","fused_score","image_path","clip_path"])

log_df = load_event_log()

# Utility: publish alert (email + telegram) and create report/log
def publish_alert(row):
    # attachments if PDF created
    attachments = []
    pdf_path = None
    if enable_pdf:
        try:
            pdf_path = create_pdf_report(row, row.get("image_path",""), os.path.join(REPORTS_DIR, f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"))
            attachments.append(pdf_path)
        except Exception as e:
            print("PDF create fail:", e)
    # Email
    if enable_email and smtp_user and smtp_password and email_recipient:
        sub = f"ALERT: Violence at {row.get('camera')}"
        body = f"Time: {row.get('timestamp')}\nCamera: {row.get('camera')}\nScore: {row.get('fused_score')}"
        send_email_alert(smtp_server, smtp_port, smtp_user, smtp_password, email_recipient, sub, body, attachments)
    # Telegram
    if enable_telegram and telegram_token and telegram_chat:
        msg = f"ALERT: Violence at {row.get('camera')} — {row.get('fused_score')}\nTime: {row.get('timestamp')}"
        send_telegram_alert(telegram_token, telegram_chat, msg, photo_path=row.get("image_path"))
    # Save log
    log_event_row(row)

# ============ MODE: WEBCAM ============
if mode == "🎥 Real-Time Webcam":
    run = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])
    prediction_text = st.empty()
    alert_box = st.empty()

    webcam_audio = st.file_uploader("Optional audio to fuse (wav, mp3)", type=["wav","mp3"])

    if run:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Cannot open webcam")
            st.stop()

        frame_buffer = deque(maxlen=FRAMES_PER_VIDEO)
        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed reading from webcam")
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(rgb)
            frame_buffer.append(rgb)

            if len(frame_buffer) == FRAMES_PER_VIDEO:
                frames = list(frame_buffer)
                label, conf = predict_from_frames(frames)
                audio_score = 0.0
                if webcam_audio is not None and VideoFileClip is not None:
                    tmp_a = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(webcam_audio.name)[1])
                    tmp_a.write(webcam_audio.read())
                    tmp_a.close()
                    audio_score = analyze_audio_heuristic(tmp_a.name) if librosa is not None else 0.0
                    try:
                        os.remove(tmp_a.name)
                    except Exception:
                        pass
                emotion_score = detect_emotion_score(frames) if enable_emotion else 0.0
                weapon_score = detect_weapon_score(frames) if enable_weapon else 0.0

                # fusion (weights chosen to emphasize video model)
                fused = (0.5 * conf) + (0.25 * audio_score) + (0.15 * emotion_score) + (0.1 * weapon_score)
                prediction_text.markdown(f"### Prediction: {label} (V:{conf:.2f} A:{audio_score:.2f} E:{emotion_score:.2f} W:{weapon_score:.2f} → Fused:{fused:.2f})")

                if fused >= FUSED_THRESHOLD and label == "Violence" or demo_trigger:
                    alert_box.markdown("<div class='alert-box'>🚨 VIOLENCE DETECTED!</div>", unsafe_allow_html=True)
                    img_path, clip_path = save_detection_artifacts(frames, image_prefix=cam_location.replace(" ","_"))
                    row = {
                        "timestamp": datetime.now().isoformat(),
                        "camera": cam_location,
                        "label": label,
                        "video_conf": float(conf),
                        "audio_score": float(audio_score),
                        "emotion_score": float(emotion_score),
                        "weapon_score": float(weapon_score),
                        "fused_score": float(fused),
                        "image_path": img_path,
                        "clip_path": clip_path
                    }
                    # publish (email/telegram), log, pdf
                    publish_alert(row)

                    # TTS + siren
                    if enable_tts:
                        speak_async(f"Attention! Unusual activity detected at {cam_location}. Please check the dashboard.")
                    if enable_siren and siren_file:
                        play_siren(siren_file)
                else:
                    alert_box.empty()

                frame_buffer.clear()

            time.sleep(0.02)
        cap.release()

# ============ MODE: IMAGE UPLOAD ============
elif mode == "📸 Image Upload":
    uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        frames = [image] * FRAMES_PER_VIDEO
        label, conf = predict_from_frames(frames)
        audio_score = 0.0
        emotion_score = detect_emotion_score(frames) if enable_emotion else 0.0
        weapon_score = detect_weapon_score(frames) if enable_weapon else 0.0
        fused = (0.5 * conf) + (0.25 * audio_score) + (0.15 * emotion_score) + (0.1 * weapon_score)
        st.markdown(f"### Prediction: {label} (Fused: {fused:.2f})")

        if fused >= FUSED_THRESHOLD and label == "Violence" or demo_trigger:
            st.markdown("<div class='alert-box'>🚨 VIOLENCE DETECTED!</div>", unsafe_allow_html=True)
            img_path, clip_path = save_detection_artifacts(frames, image_prefix=cam_location.replace(" ","_"))
            row = {
                "timestamp": datetime.now().isoformat(),
                "camera": cam_location,
                "label": label,
                "video_conf": float(conf),
                "audio_score": float(audio_score),
                "emotion_score": float(emotion_score),
                "weapon_score": float(weapon_score),
                "fused_score": float(fused),
                "image_path": img_path,
                "clip_path": clip_path
            }
            publish_alert(row)
            if enable_tts:
                speak_async(f"Sir, violent activity detected at {cam_location}.")
        else:
            st.success("✅ No violence detected.")

# ============ MODE: VIDEO UPLOAD ============
elif mode == "🎬 Video Upload":
    uploaded = st.file_uploader("Upload a video", type=["mp4","avi","mov","mkv"])
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(uploaded.read())
        tmp.close()
        st.video(tmp.name)
        cap = cv2.VideoCapture(tmp.name)
        frames = []
        success, frame = cap.read()
        while success:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            success, frame = cap.read()
        cap.release()

        if len(frames) == 0:
            st.error("No frames found")
        else:
            sampled = sample_frames(frames, k=FRAMES_PER_VIDEO)
            label, conf = predict_from_frames(sampled)
            audio_score = 0.0
            if VideoFileClip is not None:
                try:
                    tmp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                    tmp_audio.close()
                    extract_audio_from_video(tmp.name, tmp_audio.name)
                    audio_score = analyze_audio_heuristic(tmp_audio.name)
                    os.remove(tmp_audio.name)
                except Exception:
                    audio_score = 0.0
            emotion_score = detect_emotion_score(sampled) if enable_emotion else 0.0
            weapon_score = detect_weapon_score(sampled) if enable_weapon else 0.0
            fused = (0.5 * conf) + (0.25 * audio_score) + (0.15 * emotion_score) + (0.1 * weapon_score)
            st.markdown(f"### Prediction: {label} (Fused: {fused:.2f})")
            if fused >= FUSED_THRESHOLD and label == "Violence" or demo_trigger:
                st.markdown("<div class='alert-box'>🚨 VIOLENCE DETECTED!</div>", unsafe_allow_html=True)
                img_path, clip_path = save_detection_artifacts(sampled, image_prefix=cam_location.replace(" ","_"))
                row = {
                    "timestamp": datetime.now().isoformat(),
                    "camera": cam_location,
                    "label": label,
                    "video_conf": float(conf),
                    "audio_score": float(audio_score),
                    "emotion_score": float(emotion_score),
                    "weapon_score": float(weapon_score),
                    "fused_score": float(fused),
                    "image_path": img_path,
                    "clip_path": clip_path
                }
                publish_alert(row)
                if enable_tts:
                    speak_async(f"Sir, violent activity detected at {cam_location}.")
            else:
                st.success("✅ No violence detected in video.")
        try:
            os.remove(tmp.name)
        except Exception:
            pass

# ============ MODE: ANALYTICS ============
elif mode == "📊 Analytics / Reports":
    st.header("Event Log & Analytics")
    log_df = load_event_log()
    if log_df.empty:
        st.info("No events logged yet")
    else:
        st.dataframe(log_df.sort_values(by='timestamp', ascending=False).reset_index(drop=True))
        if show_analytics:
            st.subheader("Detection Trends")
            df = log_df.copy()
            # convert timestamp to datetime safely
            try:
                df['t'] = pd.to_datetime(df['timestamp'])
                df['hour'] = df['t'].dt.hour
                hourly = df.groupby('hour').size().reset_index(name='count')
                if px is not None:
                    fig = px.bar(hourly, x='hour', y='count', title='Detections by Hour')
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.bar_chart(hourly.set_index('hour'))
            except Exception:
                st.write("Could not build time-series chart.")

    # reports (pdf list)
    pdfs = [os.path.join(REPORTS_DIR,f) for f in os.listdir(REPORTS_DIR) if f.lower().endswith('.pdf')]
    if pdfs:
        st.subheader("Generated PDF Reports")
        for p in sorted(pdfs, reverse=True):
            with open(p,'rb') as f:
                st.download_button(label=f"Download {os.path.basename(p)}", data=f.read(), file_name=os.path.basename(p), mime='application/pdf')

# ============ SURVEILLANCE MAP (optional) ============
if show_map:
    st.sidebar.subheader("Surveillance Map")
    # example camera positions - in real deployment make configurable
    cameras = [
        {"name":"Cam-1","lat":12.9716,"lon":77.5946},
        {"name":"Cam-2","lat":12.9726,"lon":77.5956},
        {"name":"Cam-3","lat":12.9706,"lon":77.5936}
    ]
    map_col = st.sidebar.container()
    if folium is not None and st_folium is not None:
        m = folium.Map(location=[cameras[0]['lat'], cameras[0]['lon']], zoom_start=16)
        # color markers based on last event
        events = load_event_log()
        last_by_cam = {}
        for _, r in events.iterrows():
            last_by_cam[r['camera']] = r
        for c in cameras:
            last = last_by_cam.get(c['name'])
            color = 'green'
            popup = c['name']
            if last is not None and last.get('label')=='Violence':
                color='red'
                popup = f"{c['name']} - ALERT {last.get('fused_score'):.2f} @ {last.get('timestamp')}"
            folium.CircleMarker([c['lat'], c['lon']], radius=8, color=color, fill=True, fill_color=color, popup=popup).add_to(m)
        st_folium(m, width=300, height=300)
    else:
        st.sidebar.info("Folium / streamlit_folium not installed — map disabled.")

st.info("Demo ready. For expo: use 'Trigger Demo Alert' to simulate an incident. Store secrets in Streamlit secrets or environment variables for production.")
