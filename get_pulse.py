from flask import Flask, render_template, Response, jsonify, send_file
import threading
import argparse
import socket
import datetime
import numpy as np
import os
import cv2
import joblib
import mediapipe as mp

from lib.device import Camera
from lib.processors import findFaceGetPulse
from lib.interface import plotXY, waitKey, destroyWindow
from cv2 import imencode, moveWindow

app = Flask(__name__)

# --- Argument parser ---
parser = argparse.ArgumentParser()
parser.add_argument('--udp', default=None)
args = parser.parse_args()

# --- Load ML models ---
stress_model = joblib.load('stress_model.pkl')
health_model = joblib.load('health_score_model.pkl')


class PulseApp:
    def __init__(self, args):
        # UDP Setup
        self.send_udp = False
        self.udp = None
        self.sock = None
        if args.udp:
            ip, port = args.udp.split(":") if ":" in args.udp else (args.udp, 5005)
            self.udp = (ip, int(port))
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.send_udp = True

        # Camera setup
        self.cameras = [Camera(i) for i in range(3) if Camera(i).valid]
        self.selected_cam = 0

        # Processor setup
        self.processor = findFaceGetPulse(
            bpm_limits=[50, 160],
            data_spike_limit=2500.0,
            face_detector_smoothness=10.0
        )
        self.bpm_plot = False
        self.running = False
        self.latest_frame = None
        self.plot_title = "Pulse Plot"
        self.graph_data = []

        # File logging setup
        self.readings_log_file = "data/live_readings.txt"
        os.makedirs("data", exist_ok=True)
        with open(self.readings_log_file, 'w') as f:
            f.write("Timestamp,BPM,SpO2,Stress,HealthScore\n")

        # Hand detection setup
        self.hand_warning = False
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

    # --- Hand Detection ---
    def detect_hand(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        if results.multi_hand_landmarks:
            self.hand_warning = True
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        else:
            self.hand_warning = False

    # --- Camera & Plot Toggles ---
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

    # --- Frame & Graph ---
    def get_latest_frame(self):
        if self.latest_frame is not None:
            _, jpeg = imencode('.jpg', self.latest_frame)
            return jpeg.tobytes()
        return None

    def get_graph_data(self):
        return self.graph_data

    # --- Save CSV ---
    def save_csv(self):
        csv_path = "data/exported_readings.csv"
        with open(self.readings_log_file, 'r') as txt_file, open(csv_path, 'w') as csv_file:
            for line in txt_file:
                csv_file.write(line)
        return csv_path

    # --- Logging with Stress & Health Score ---
    def log_reading(self, bpm, spo2):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            features = np.array([[bpm, spo2]])
            stress = stress_model.predict(features)[0]
            score = round(health_model.predict(features)[0], 2)
        except Exception as e:
            print(f"[Prediction Error] {e}")
            stress, score = "N/A", "N/A"

        with open(self.readings_log_file, 'a') as f:
            f.write(f"{timestamp},{bpm},{spo2},{stress},{score}\n")

    # --- SpO2 Estimation ---
    def get_spo2(self):
        if self.latest_frame is not None:
            try:
                roi = self.processor.face_rect
                if roi is None:
                    return None
                x, y, w, h = roi
                face = self.latest_frame[y:y+h, x:x+w]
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

    # --- Main Loop ---
    def loop(self):
        self.running = True
        last_saved_time = datetime.datetime.now()

        while self.running:
            frame = self.cameras[self.selected_cam].get_frame()

            # Hand detection
            self.detect_hand(frame)

            # Pulse processing
            self.processor.frame_in = frame
            self.processor.run(self.selected_cam)
            self.latest_frame = self.processor.frame_out.copy()

            # Save readings every 10s
            current_time = datetime.datetime.now()
            if int(self.processor.bpm) > 0 and (current_time - last_saved_time).total_seconds() >= 10:
                spo2_val = self.get_spo2() or 0
                self.log_reading(int(self.processor.bpm), spo2_val)
                last_saved_time = current_time

            # Plot display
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
                except:
                    pass

            # UDP Send
            if self.send_udp:
                self.sock.sendto(f"{self.processor.bpm}".encode(), self.udp)

            # Exit
            if waitKey(1) & 0xFF == 27:
                print("ESC pressed. Exiting...")
                self.running = False
                for cam in self.cameras:
                    cam.release()
                destroyWindow(self.plot_title)
                destroyWindow("Processed")
                os._exit(0)


# --- Flask App Routes ---
pulse_app = PulseApp(args)
thread = threading.Thread(target=pulse_app.loop)

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/start')
def start():
    global thread
    if not thread.is_alive():
        thread.start()
    return "Started"

@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            frame = pulse_app.get_latest_frame()
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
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
    return jsonify({'bpm': int(pulse_app.processor.bpm)})

@app.route('/get_graph')
def get_graph():
    return jsonify({'data': pulse_app.get_graph_data()})

@app.route('/get_spo2')
def get_spo2():
    spo2_value = pulse_app.get_spo2()
    return jsonify({'spo2': spo2_value if spo2_value is not None else '--'})

@app.route('/get_hand_warning')
def get_hand_warning():
    return jsonify({'hand_detected': pulse_app.hand_warning})

@app.route('/download_csv')
def download_csv():
    path = pulse_app.save_csv()
    return send_file(path, as_attachment=True)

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


if __name__ == '__main__':
    print("Server running. Press ESC in OpenCV window to exit.")
    app.run(host='0.0.0.0', port=5000)
