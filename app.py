import os
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pickle
import numpy as np
import cv2
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
import tensorflow as tf

class SpatialPooling(tf.keras.layers.Layer):
    def call(self, x):
        return tf.reduce_mean(x, axis=[2, 3])

IMG_SIZE = 112
FRAMES   = 24

model = load_model(
    "model/3dcnn_transformer_final.keras",
    custom_objects={"SpatialPooling": SpatialPooling}
)

with open("model/labels.pkl", "rb") as f:
    le = pickle.load(f)

if hasattr(le, 'classes_'):
    class_names = le.classes_
else:
    class_names = np.array(le)

print("✅ Classes found:", class_names)

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def load_video(path):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        return np.zeros((FRAMES, IMG_SIZE, IMG_SIZE, 3))
    frame_ids = np.linspace(0, total - 1, FRAMES, dtype=int)
    frames = []
    for fid in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE)) / 255.0
        frames.append(frame)
    cap.release()
    while len(frames) < FRAMES:
        frames.append(frames[-1])
    return np.array(frames[:FRAMES], dtype=np.float32)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "video" not in request.files:
        return jsonify({"error": "No video uploaded"}), 400

    file = request.files["video"]
    save_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(save_path)

    try:
        video = load_video(save_path)
        inp   = np.expand_dims(video, axis=0)
        preds = model.predict(inp)[0]

        top_idx = np.argsort(preds)[::-1][:3]
        results = [
            {"label": str(class_names[i]), "confidence": round(float(preds[i]) * 100, 2)}
            for i in top_idx
        ]

        os.remove(save_path)
        return jsonify({"predictions": results})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
