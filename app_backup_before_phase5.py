
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
from dotenv import load_dotenv
from flask import (
    Flask,
    jsonify,
    request,
    send_from_directory,
    render_template
)
from flask_cors import CORS
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from ultralytics import YOLO
from werkzeug.utils import secure_filename


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent

# Load environment variables from backend/.env
ENV_FILE = BACKEND_DIR / ".env"
load_dotenv(ENV_FILE)

UPLOAD_DIR = BACKEND_DIR / "uploads"
PREDICTION_DIR = BACKEND_DIR / "static" / "predictions"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
CONFIDENCE = float(os.getenv("CONFIDENCE", "0.10"))
PORT = int(os.getenv("PORT", "5000"))
DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"


# --------------------------------------------------
# 2. YOLO MODEL CONFIGURATION
# --------------------------------------------------

default_model_path = (
    ROOT_DIR
    / "runs"
    / "detect"
    / "model"
    / "training"
    / "road_damage_yolov8n-4"
    / "weights"
    / "best.pt"
)

configured_model_path = os.getenv("MODEL_PATH", "").strip()

if configured_model_path:
    MODEL_PATH = Path(configured_model_path)

    # Relative MODEL_PATH is resolved from backend/
    if not MODEL_PATH.is_absolute():
        MODEL_PATH = BACKEND_DIR / MODEL_PATH
else:
    MODEL_PATH = default_model_path

MODEL_PATH = MODEL_PATH.resolve()


# --------------------------------------------------
# 3. FLASK APPLICATION
# --------------------------------------------------

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

CORS(app)


# --------------------------------------------------
# 4. LOAD YOLO MODEL ONCE
# --------------------------------------------------

model = None
model_load_error = None

try:
    if MODEL_PATH.is_file():
        model = YOLO(str(MODEL_PATH))
        print("YOLO model loaded successfully!")
        print("Model path:", MODEL_PATH)
    else:
        model_load_error = f"Model file not found: {MODEL_PATH}"
        print(model_load_error)

except Exception as exc:
    model_load_error = str(exc)
    print("YOLO loading error:", model_load_error)


# --------------------------------------------------
# 5. MONGODB CONNECTION
# --------------------------------------------------

mongo_client = None
mongo_collection = None
mongo_error = None

mongo_uri = os.getenv("MONGO_URI", "").strip()

if mongo_uri:
    try:
        mongo_client = MongoClient(
            mongo_uri,
            serverSelectionTimeoutMS=5000
        )

        mongo_client.admin.command("ping")

        db = mongo_client[
            os.getenv("MONGO_DB", "road_damage_db")
        ]

        mongo_collection = db[
            os.getenv("MONGO_COLLECTION", "predictions")
        ]

        print("MongoDB connected successfully!")

    except Exception as exc:
        mongo_error = str(exc)
        mongo_collection = None
        print("MongoDB connection error:", mongo_error)

else:
    mongo_error = "MONGO_URI is not configured"
    print(mongo_error)


# --------------------------------------------------
# 6. HELPER FUNCTIONS
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def serialize_detection(box, names):

    class_id = int(box.cls[0].item())

    return {
        "class_id": class_id,
        "damage_type": str(names[class_id]),
        "confidence": round(float(box.conf[0].item()), 4),
        "bbox_xyxy": [
            round(float(value), 2)
            for value in box.xyxy[0].tolist()
        ]
    }


# --------------------------------------------------
# 7. FRONTEND DASHBOARD
# --------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html")


# --------------------------------------------------
# 8. HEALTH CHECK API
# --------------------------------------------------

@app.get("/api/health")
def health():

    mongodb_connected = False
    current_mongo_error = mongo_error

    if mongo_client is not None:
        try:
            mongo_client.admin.command("ping")
            mongodb_connected = True
            current_mongo_error = None

        except Exception as exc:
            current_mongo_error = str(exc)

    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
        "model_error": model_load_error,
        "mongodb_connected": mongodb_connected,
        "mongodb_error": current_mongo_error
    }), 200


# --------------------------------------------------
# 9. ROAD DAMAGE PREDICTION API
# --------------------------------------------------

@app.post("/api/predict")
def predict():

    if model is None:
        return jsonify({
            "error": "YOLO model is not loaded",
            "details": model_load_error
        }), 503

    if "image" not in request.files:
        return jsonify({
            "error": "Upload an image using the image form-data field"
        }), 400

    image_file = request.files["image"]

    if not image_file or image_file.filename == "":
        return jsonify({
            "error": "No image selected"
        }), 400

    if not allowed_file(image_file.filename):
        return jsonify({
            "error": "Only JPG, JPEG and PNG images are allowed"
        }), 400

    safe_name = secure_filename(image_file.filename)

    if not safe_name:
        return jsonify({
            "error": "Invalid image filename"
        }), 400

    unique_id = uuid.uuid4().hex

    saved_name = f"{unique_id}_{safe_name}"

    image_path = UPLOAD_DIR / saved_name

    annotated_name = f"{unique_id}_annotated.jpg"
    annotated_path = PREDICTION_DIR / annotated_name

    try:

        # Save uploaded image
        image_file.save(image_path)

        # Validate image
        image = cv2.imread(str(image_path))

        if image is None:
            image_path.unlink(missing_ok=True)

            return jsonify({
                "error": "Invalid or unreadable image"
            }), 400

        # Run YOLO prediction
        results = model.predict(
            source=str(image_path),
            conf=CONFIDENCE,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        # Extract detections
        detections = [
            serialize_detection(box, result.names)
            for box in result.boxes
        ] if result.boxes is not None else []

        # Create annotated image
        annotated = result.plot()

        if not cv2.imwrite(str(annotated_path), annotated):
            raise RuntimeError(
                "Could not save annotated prediction image"
            )

        created_at = datetime.now(timezone.utc)

        location = request.form.get(
            "location", ""
        ).strip() or None

        # MongoDB record
        record = {
            "image_filename": saved_name,
            "annotated_filename": annotated_name,
            "created_at": created_at,
            "detection_count": len(detections),
            "detections": detections,
            "location": location
        }

        saved_to_mongodb = False
        record_id = None
        current_mongo_error = None

        if mongo_collection is not None:

            try:
                insert_result = mongo_collection.insert_one(record)

                record_id = str(insert_result.inserted_id)
                saved_to_mongodb = True

            except PyMongoError as exc:
                current_mongo_error = str(exc)

        else:
            current_mongo_error = mongo_error or (
                "MongoDB is not connected"
            )

        return jsonify({
            "message": "Prediction completed successfully",
            "prediction_id": record_id,

            "image_url": f"/api/uploads/{saved_name}",
            "annotated_image_url": (
                f"/api/predictions/{annotated_name}"
            ),

            "detection_count": len(detections),
            "detections": detections,

            "created_at": created_at.isoformat(),
            "location": location,

            "saved_to_mongodb": saved_to_mongodb,
            "mongodb_message": current_mongo_error

        }), 200

    except Exception as exc:

        image_path.unlink(missing_ok=True)
        annotated_path.unlink(missing_ok=True)

        return jsonify({
            "error": "Prediction failed",
            "details": str(exc)
        }), 500


# --------------------------------------------------
# 10. ORIGINAL UPLOADED IMAGE
# --------------------------------------------------

@app.get("/api/uploads/<path:filename>")
def uploaded_image(filename):

    return send_from_directory(
        UPLOAD_DIR,
        filename
    )
 
@app.route("/reports")
def reports_page():
    return render_template("reports.html")


# --------------------------------------------------
# 11. ANNOTATED PREDICTION IMAGE
# --------------------------------------------------

@app.get("/api/predictions/<path:filename>")
def annotated_image(filename):

    return send_from_directory(
        PREDICTION_DIR,
        filename
    )


# --------------------------------------------------
# 12. MONGODB PREDICTION HISTORY API
# --------------------------------------------------

@app.get("/api/history")
def history():

    if mongo_collection is None:
        return jsonify({
            "error": "MongoDB is not connected",
            "details": mongo_error or "Check backend/.env"
        }), 503

    try:

        limit = min(
            max(int(request.args.get("limit", "20")), 1),
            100
        )

        records = list(
            mongo_collection.find()
            .sort("created_at", -1)
            .limit(limit)
        )

        output = []

        for item in records:

            created_at = item.get("created_at")

            # Support older manually inserted test documents
            if not isinstance(created_at, datetime):
                created_at = item.get("date")

            if isinstance(created_at, dict):
                created_at = None

            output.append({

                "id": str(item["_id"]),

                "image_filename": item.get("image_filename"),

                "annotated_filename": item.get(
                    "annotated_filename"
                ),

                "image_url": (
                    f"/api/uploads/{item['image_filename']}"
                    if item.get("image_filename") else None
                ),

                "annotated_image_url": (
                    f"/api/predictions/{item['annotated_filename']}"
                    if item.get("annotated_filename") else None
                ),

                "created_at": (
                    created_at.isoformat()
                    if isinstance(created_at, datetime)
                    else None
                ),

                "detection_count": item.get(
                    "detection_count", 0
                ),

                "detections": item.get("detections", []),

                "location": item.get("location"),

                "damage_type": item.get("damage_type"),

                "confidence": item.get("confidence"),

                "status": item.get("status")

            })

        return jsonify({
            "count": len(output),
            "history": output
        }), 200

    except Exception as exc:

        return jsonify({
            "error": "Could not retrieve prediction history",
            "details": str(exc)
        }), 500


# --------------------------------------------------
# 13. UPLOAD SIZE ERROR
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": (
            f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit"
        )
    }), 413


# --------------------------------------------------
# 14. START FLASK SERVER
# --------------------------------------------------

if __name__ == "__main__":

    print("\n-----------------------------------")
    print(" AI ROAD DAMAGE DETECTION SYSTEM")
    print("-----------------------------------")
    print("Model loaded:", model is not None)
    print("MongoDB configured:", mongo_collection is not None)
    print("Dashboard: http://127.0.0.1:5000/")
    print("-----------------------------------\n")

    app.run(
        host="127.0.0.1",
        port=PORT,
        debug=DEBUG
    )
