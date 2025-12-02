import os
import threading
import socket
import datetime
import argparse
import json
import numpy as np
import joblib
import cv2
import requests
import time
from flask import Flask, render_template, Response, jsonify, send_file
import mediapipe as mp

from lib.device import Camera
from lib.processors import findFaceGetPulse
from lib.interface import plotXY, waitKey, destroyWindow
from cv2 import imencode, moveWindow

app = Flask(__name__, static_folder="static", template_folder="templates")

# --- Argparser ---
parser = argparse.ArgumentParser()
parser.add_argument('--udp', default=None)
args = parser.parse_args()

# --- Load ML models (adjust paths if needed) ---
stress_model = joblib.load('stress_model.pkl')
health_model = joblib.load('health_score_model.pkl')

# --- Gemini / LLM configuration (env) ---
GEMINI_API_KEY = "AIzaSyCg7EYEU6bVGJ2sVCIzT7CYlV7GlpjG0M8"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

GEMINI_ENABLED = True  # Enable or disable Gemini API calls globally


def generate_nutrition_suggestion(bpm, spo2, stress, health_score):
    prompt_text = f"""
You are a professional nutritionist. Based on vitals below, return strict JSON:
{{"summary": "...", "suggestions":[{{"meal":"Breakfast|Lunch|Dinner|Snack","food":"...","portion":"...","reason":"..."}}]}}
Vitals:
- Heart rate (bpm): {bpm}
- SpO2: {spo2}
- Stress: {stress}
- Health score: {health_score}
Constraints:
- If SpO2 < 92, emphasize oxygen-friendly foods & recommend checking medically.
- If stress is high, include calming/magnesium-rich snacks and hydration tips.
- If bpm > 100, avoid caffeine and heavy meals.
Keep JSON only.
"""

    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": GEMINI_API_KEY
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt_text}
                ]
            }
        ]
    }

    try:
        response = requests.post(GEMINI_API_URL, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        data = response.json()
        print("[Gemini API response]", json.dumps(data, indent=2))

        candidates = data.get("candidates", [])
        if not candidates:
            return {"error": "No candidates from Gemini API."}

        output_text = candidates[0].get("content", {}).get("parts", [])[0].get("text", "").strip()

        start = output_text.find('{')
        end = output_text.rfind('}')
        if start != -1 and end != -1 and end > start:
            json_str = output_text[start:end + 1]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError as je:
                print(f"[JSON Decode Error] {je}")
                return {"raw": output_text}
        else:
            return {"raw": output_text}

    except Exception as e:
        print(f"[Gemini request failed] {e}")
        return {"error": f"Gemini request failed: {e}"}


class PulseApp:
    def __init__(self, args):
        # UDP
        self.send_udp = False
        self.udp = None
        self.sock = None
        if args.udp:
            ip, port = args.udp.split(":") if ":" in args.udp else (args.udp, 5005)
            self.udp = (ip, int(port))
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.send_udp = True

        # cameras - instantiate each camera once to avoid overhead
        self.cameras = []
        for i in range(3):
            cam = Camera(i)
            if cam.valid:
                self.cameras.append(cam)
        if not self.cameras:
            raise RuntimeError("No valid cameras found.")
        self.selected_cam = 0

        # processor
        self.processor = findFaceGetPulse(bpm_limits=[50, 160], data_spike_limit=2500.0, face_detector_smoothness=10.0)
        self.bpm_plot = False
        self.running = False
        self.latest_frame = None
        self.plot_title = "Pulse Plot"
        self.graph_data = []

        # logging
        os.makedirs("data", exist_ok=True)
        self.readings_log_file = "data/live_readings.txt"
        with open(self.readings_log_file, 'w') as f:
            f.write("Timestamp,BPM,SpO2,Stress,HealthScore,NutritionSummary\n")

        # hand detection
        self.hand_warning = False
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                         min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_draw = mp.solutions.drawing_utils

        # MediaPipe Face Detection initialization
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )

    def detect_hand(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        if results.multi_hand_landmarks:
            self.hand_warning = True
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        else:
            self.hand_warning = False

    def detect_face(self, frame):
        # --- UPDATED: Restrict rPPG area to forehead ---
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)
        if results.detections:
            ih, iw, _ = frame.shape
            # Use only first detected face
            detection = results.detections[0]
            bboxC = detection.location_data.relative_bounding_box
            x = int(bboxC.xmin * iw)
            y = int(bboxC.ymin * ih)
            w = int(bboxC.width * iw)
            h = int(bboxC.height * ih)

            # Calculate forehead rectangle inside face bounding box
            forehead_y = y
            forehead_h = int(h * 0.25)  # Top 25% height for forehead
            forehead_x = x + int(w * 0.25)  # Middle 50% width (start at 25%)
            forehead_w = int(w * 0.5)

            # Clamp forehead ROI inside frame
            forehead_x = max(0, forehead_x)
            forehead_y = max(0, forehead_y)
            forehead_w = min(forehead_w, iw - forehead_x)
            forehead_h = min(forehead_h, ih - forehead_y)

            # Draw rectangle on forehead region (yellow)
            cv2.rectangle(frame, (forehead_x, forehead_y), (forehead_x + forehead_w, forehead_y + forehead_h), (0, 255, 255), 2)

            # Draw rectangle on full face (green)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 1)

            # Update processor.face_rect to forehead ROI for pulse detection
            self.processor.face_rect = (forehead_x, forehead_y, forehead_w, forehead_h)

            return True
        return False

    def toggle_cam(self):
        if len(self.cameras) > 1:
            destroyWindow(self.plot_title)
            self.selected_cam = (self.selected_cam + 1) % len(self.cameras)
            print(f"Switched to camera {self.selected_cam}")

    def toggle_search(self):
        self.processor.find_faces_toggle()
        print("Toggled Face Lock")

    def toggle_plot(self):
        self.bpm_plot = not self.bpm_plot
        print(f"Plot {'enabled' if self.bpm_plot else 'disabled'}")

    def get_latest_frame(self):
        if self.latest_frame is not None:
            _, jpeg = imencode('.jpg', self.latest_frame)
            return jpeg.tobytes()
        return None

    def get_graph_data(self):
        return self.graph_data

    def save_csv(self):
        csv_path = "data/exported_readings.csv"
        with open(self.readings_log_file, 'r') as txt_file, open(csv_path, 'w') as csv_file:
            for line in txt_file:
                csv_file.write(line)
        return csv_path

    def log_reading(self, bpm, spo2):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            features = np.array([[bpm, spo2]])
            stress = stress_model.predict(features)[0]
            score = round(health_model.predict(features)[0], 2)
        except Exception as e:
            print(f"[Prediction Error] {e}")
            stress, score = "N/A", "N/A"

        nutrition_summary = "Gemini suggestion deferred"

        with open(self.readings_log_file, 'a') as f:
            f.write(f"{timestamp},{bpm},{spo2},{stress},{score},{nutrition_summary}\n")
        return {"timestamp": timestamp, "bpm": bpm, "spo2": spo2, "stress": stress, "health_score": score,
                "nutrition_summary": nutrition_summary}

    def get_spo2(self):
        if self.latest_frame is not None:
            try:
                roi = self.processor.face_rect
                if roi is None:
                    return None
                x, y, w, h = roi
                face = self.latest_frame[y:y + h, x:x + w]
                if face.size == 0:
                    return None
                r_mean = np.mean(face[:, :, 2])
                g_mean = np.mean(face[:, :, 1])
                if g_mean == 0:
                    return None
                ratio = r_mean / g_mean
                spo2 = 100 - 5 * ratio
                return round(np.clip(spo2, 0, 100), 2)
            except Exception as e:
                print(f"[SpO2 Error] {e}")
        return None

    def loop(self):
        self.running = True
        last_saved_time = datetime.datetime.now()
        while self.running:
            start_time = time.time()

            frame = self.cameras[self.selected_cam].get_frame()

            # hand detection
            self.detect_hand(frame)

            # MediaPipe face detection with forehead ROI
            face_found = self.detect_face(frame)

            if face_found:
                self.processor.frame_in = frame
                self.processor.run(self.selected_cam)
                self.latest_frame = self.processor.frame_out.copy()
            else:
                # No face found: clear bpm, no rectangle, show plain frame
                self.processor.bpm = 0
                self.latest_frame = frame.copy()

            # periodic save every 10s
            current_time = datetime.datetime.now()
            if int(self.processor.bpm) > 0 and (current_time - last_saved_time).total_seconds() >= 10:
                spo2_val = self.get_spo2() or 0
                self.log_reading(int(self.processor.bpm), spo2_val)
                last_saved_time = current_time

            # plot handling
            if self.bpm_plot:
                try:
                    if len(self.processor.times) >= 10 and len(self.processor.samples) >= 10:
                        self.graph_data = list(zip(self.processor.times[-50:], self.processor.samples[-50:]))
                        plotXY(
                            [[self.processor.times, self.processor.samples],
                             [self.processor.freqs, self.processor.fft]],
                            labels=[False, True],
                            showmax=[False, "bpm"],
                            label_ndigits=[0, 0],
                            showmax_digits=[0, 1],
                            skip=[3, 3],
                            name=self.plot_title,
                            bg=self.processor.slices[0]
                        )
                        moveWindow(self.plot_title, 10, 10)
                except Exception as e:
                    print(f"[Plot Error] {e}")
            else:
                try:
                    destroyWindow(self.plot_title)
                except Exception:
                    pass

            # UDP
            if self.send_udp:
                try:
                    self.sock.sendto(f"{self.processor.bpm}".encode(), self.udp)
                except Exception:
                    pass

            # Exit key (ESC)
            if waitKey(1) & 0xFF == 27:
                print("ESC pressed. Exiting...")
                self.running = False
                for cam in self.cameras:
                    cam.release()
                destroyWindow(self.plot_title)
                destroyWindow("Processed")
                os._exit(0)

            # Limit loop rate to ~20 FPS to reduce CPU load
            elapsed = time.time() - start_time
            sleep_time = max(0, 0.05 - elapsed)  # 50 ms per loop ~20 FPS
            time.sleep(sleep_time)


# Instantiate pulse_app and thread
pulse_app = PulseApp(args)
thread = threading.Thread(target=pulse_app.loop, daemon=True)


# --- Flask routes ---
@app.route('/')
def index():
    return render_template("index.html")


@app.route('/start')
def start():
    global thread
    if not thread.is_alive():
        thread = threading.Thread(target=pulse_app.loop, daemon=True)
        thread.start()
    return "Started"


@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            frame = pulse_app.get_latest_frame()
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
            else:
                time.sleep(0.01)  # Sleep briefly to reduce CPU load when no frame

    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/toggle_cam')
def toggle_cam():
    pulse_app.toggle_cam()
    return "Camera toggled"


@app.route('/toggle_search')
def toggle_search():
    pulse_app.toggle_search()
    return "Search toggled"


@app.route('/toggle_plot')
def toggle_plot():
    pulse_app.toggle_plot()
    return "Plot toggled"


@app.route('/get_bpm')
def get_bpm():
    try:
        return jsonify({'bpm': int(pulse_app.processor.bpm)})
    except Exception:
        return jsonify({'bpm': 0})


@app.route('/get_spo2')
def get_spo2():
    spo2_value = pulse_app.get_spo2()
    return jsonify({'spo2': spo2_value if spo2_value is not None else '--'})


@app.route('/get_hand_warning')
def get_hand_warning():
    return jsonify({'hand_detected': pulse_app.hand_warning})


@app.route('/predict_health')
def predict_health():
    bpm = int(pulse_app.processor.bpm)
    spo2 = pulse_app.get_spo2()
    if bpm == 0 or spo2 is None:
        return jsonify({'stress': 'Unavailable', 'health_score': '--'})
    features = np.array([[bpm, spo2]])
    stress = stress_model.predict(features)[0]
    score = round(health_model.predict(features)[0], 2)
    return jsonify({'stress': stress, 'health_score': score})


@app.route('/download_csv')
def download_csv():
    path = pulse_app.save_csv()
    return send_file(path, as_attachment=True)


@app.route('/get_ai_suggestion')
def get_ai_suggestion():
    try:
        bpm = int(pulse_app.processor.bpm)
        spo2 = pulse_app.get_spo2()
        if bpm == 0 or spo2 is None:
            return jsonify({'error': 'Vitals unavailable - cannot generate suggestion.'}), 400
        try:
            stress = stress_model.predict(np.array([[bpm, spo2]]))[0]
            score = round(health_model.predict(np.array([[bpm, spo2]]))[0], 2)
        except Exception:
            stress, score = "N/A", "N/A"
        suggestion = generate_nutrition_suggestion(bpm, spo2, stress, score)
        return jsonify({'suggestion': suggestion})
    except Exception as e:
        return jsonify({'error': f'Failed to generate suggestion: {e}'}), 500


if __name__ == "__main__":
    print("Starting server on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000)
