import cv2
import os
from datetime import datetime
from flask import Flask, Response, request, jsonify, render_template, send_from_directory
from ultralytics import YOLO
from supabase import create_client

# --- Supabase setup ---
SUPABASE_URL = os.getenv("SUPABASE_URL", "https://foobjfesygnitwirmrda.supabase.co")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImlvZnV0Z3dsdWd1cmZ5dXZyeXJwIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc1ODk3NzUyMCwiZXhwIjoyMDc0NTUzNTIwfQ.KdidAlYp4aU-Mz34vhZ5fzdl4nQROJ-kAG3AGbGrJOA")
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# --- YOLO model ---
model = YOLO("best.pt")   # keep best.pt in same folder

# --- Flask app ---
app = Flask(__name__)


def log_detections(results):
    """Save detections into Supabase"""
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            timestamp_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if confidence > 0.5:
                data = {
                    "timestamp": timestamp_now,
                    "ship_type": label,
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }
                try:
                    supabase.table("detections").insert(data).execute()
                except Exception as e:
                    print(f"Supabase logging failed: {e}")


def get_detections_list(results):
    """Helper to extract a list of detection dicts for the frontend"""
    detections = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if confidence > 0.5:
                detections.append({
                    "ship_type": label,
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                })
    return detections


@app.route("/")
def home():
    """Serve the gorgeous Web UI"""
    return render_template("index.html")


@app.route("/status")
def status():
    """API health status"""
    return jsonify({"status": "running", "message": "YOLO detection service active"})


@app.route("/output/<path:filename>")
def output_file(filename):
    """Serve processed media files directly"""
    return send_from_directory(".", filename)


@app.route("/upload", methods=["POST"])
def upload():
    """Upload an image or video for detection"""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    filepath = f"uploads/{file.filename}"
    os.makedirs("uploads", exist_ok=True)
    file.save(filepath)

    detections = []

    # If video, process frame by frame
    if filepath.lower().endswith((".mp4", ".avi", ".mov")):
        cap = cv2.VideoCapture(filepath)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        outpath = "processed_" + file.filename
        out = cv2.VideoWriter(outpath, fourcc, 20.0, (640, 480))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model.predict(frame)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)
            log_detections(results)
            detections.extend(get_detections_list(results))

        cap.release()
        out.release()
        return jsonify({
            "status": "done", 
            "processed_video": outpath,
            "detections": detections[:50] # cap output size
        })

    else:  # If image
        img = cv2.imread(filepath)
        results = model.predict(img)
        annotated_img = results[0].plot()
        outpath = "processed_" + file.filename
        cv2.imwrite(outpath, annotated_img)
        log_detections(results)
        detections = get_detections_list(results)
        return jsonify({
            "status": "done", 
            "processed_image": outpath,
            "detections": detections
        })


@app.route("/video_feed")
def video_feed():
    """Stream last processed video frame (demo)"""
    cap = cv2.VideoCapture("processed_sample.mp4")

    def generate():
        while True:
            success, frame = cap.read()
            if not success:
                break
            _, buffer = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
