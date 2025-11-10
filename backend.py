from flask import Flask, render_template, Response, jsonify, request
import cv2
import dlib
from scipy.spatial import distance as dist
from collections import deque
import time
import threading
import numpy as np
from PIL import Image

app = Flask(__name__)

# ------------------------
# Global variables
# ------------------------
camera = None
latest_frame = None
frame_lock = threading.Lock()

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 3
PERCLOS_WINDOW = 60  # seconds

blink_count = 0
frame_counter = 0
ear_value = 0.0
perclos_value = 0.0
suggestion_text = "Good"
face_detected = False

lStart, lEnd = 36, 42
rStart, rEnd = 42, 48

eye_closure_times = deque()
ear_history = deque(maxlen=5)  # For smoothing EAR

# ------------------------
# EAR calculation
# ------------------------
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ------------------------
# Thread to capture frames continuously
# ------------------------
def capture_frames():
    global camera, latest_frame
    while camera and camera.isOpened():
        ret, frame = camera.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (640, 480))
        with frame_lock:
            latest_frame = frame.copy()

# ------------------------
# Frame generator for webcam feed
# ------------------------
def gen_frames():
    global blink_count, frame_counter, eye_closure_times
    global ear_value, perclos_value, suggestion_text, face_detected

    while True:
        with frame_lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 1)
        current_time = time.time()

        if len(faces) > 0:
            face_detected = True
            face = faces[0]
            shape = predictor(gray, face)

            leftEye = []
            rightEye = []

            # Draw green dots for eyes
            for i in range(lStart, lEnd):
                x, y = shape.part(i).x, shape.part(i).y
                leftEye.append((x, y))
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            for i in range(rStart, rEnd):
                x, y = shape.part(i).x, shape.part(i).y
                rightEye.append((x, y))
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear_raw = (leftEAR + rightEAR) / 2.0

            # Smooth EAR for display
            ear_history.append(ear_raw)
            ear_value = sum(ear_history) / len(ear_history)

            # Blink detection using raw EAR
            if ear_raw < EAR_THRESHOLD:
                frame_counter += 1
            else:
                if frame_counter >= CONSEC_FRAMES:
                    blink_count += 1
                    eye_closure_times.append(current_time)
                frame_counter = 0

            # PERCLOS (Percentage of Eye Closure over time)
            while eye_closure_times and eye_closure_times[0] < current_time - PERCLOS_WINDOW:
                eye_closure_times.popleft()
            perclos_value = (len(eye_closure_times) / max(1, PERCLOS_WINDOW * 30)) * 100

            # ------------------------
            # Smart Suggestion Logic
            # ------------------------
            if not face_detected:
                suggestion_text = "No face detected"
            elif ear_value < 0.20:
                suggestion_text = "⚠️ Eye strain detected! Take a short break."
            elif blink_count < 5:
                suggestion_text = "👁️ Low blink rate — Keep blinking to avoid dryness!"
            elif perclos_value > 0.4:
                suggestion_text = "😴 Drowsiness detected! Please rest."
            elif 0.20 <= ear_value <= 0.30:
                suggestion_text = "🙂 Good condition, eyes are active."
            else:
                suggestion_text = "Normal"

        else:
            # No face detected
            face_detected = False
            ear_value = 0.0
            perclos_value = 0.0
            suggestion_text = "No face detected"

        # Overlay EAR on frame
        cv2.putText(frame, f"EAR: {ear_value:.2f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ------------------------
# Flask routes
# ------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/start")
def start():
    global camera, blink_count, frame_counter, eye_closure_times
    if camera is None:
        camera = cv2.VideoCapture(0)
        blink_count = 0
        frame_counter = 0
        eye_closure_times = deque()
        threading.Thread(target=capture_frames, daemon=True).start()
    return "Camera started"

@app.route("/stop")
def stop():
    global camera, latest_frame, blink_count, perclos_value, ear_value, suggestion_text
    if camera:
        camera.release()
        camera = None
    latest_frame = None
    blink_count = 0
    ear_value = 0.0
    perclos_value = 0.0
    suggestion_text = "Stopped. Restart to monitor."
    return "Camera stopped"

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/metrics")
def metrics():
    return jsonify({
        "ear": round(ear_value, 2),
        "blink_count": blink_count,
        "perclos": round(perclos_value, 2),
        "suggestion": suggestion_text,
        "face_detected": face_detected
    })

# ------------------------
# Right-side image prediction
# ------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"prediction": "No file uploaded"})
    
    file = request.files["file"]
    img = Image.open(file.stream).convert("RGB")
    frame = np.array(img)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    
    if len(faces) == 0:
        return jsonify({"prediction": "Eyes Opened"})
    
    face = faces[0]
    shape = predictor(gray, face)
    
    leftEye = [(shape.part(i).x, shape.part(i).y) for i in range(lStart, lEnd)]
    rightEye = [(shape.part(i).x, shape.part(i).y) for i in range(rStart, rEnd)]
    
    leftEAR = eye_aspect_ratio(leftEye)
    rightEAR = eye_aspect_ratio(rightEye)
    ear = (leftEAR + rightEAR) / 2.0
    
    prediction = "Eyes Closed" if ear < EAR_THRESHOLD else "Eyes Open"
    
    return jsonify({"prediction": prediction})

# ------------------------
if __name__ == "__main__":
    app.run(debug=True)
