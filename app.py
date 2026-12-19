
import os
import io
import csv
import uuid
import traceback
from pathlib import Path
from functools import wraps
from collections import Counter
from datetime import datetime, timezone, timedelta

import cv2
from dotenv import load_dotenv
from flask import (
    Flask, jsonify, request, send_file,
    send_from_directory, render_template,
    redirect, url_for, flash, make_response
)
from flask_cors import CORS
from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from bson import ObjectId
from bson.errors import InvalidId
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from werkzeug.security import (
    generate_password_hash, check_password_hash
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")

UPLOAD_DIR = BACKEND_DIR / "uploads"
PREDICTION_DIR = BACKEND_DIR / "static" / "predictions"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
CONFIDENCE = float(os.getenv("CONFIDENCE", "0.10"))
PORT = int(os.getenv("PORT", "5000"))
DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"


# ==================================================
# 2. YOLO MODEL CONFIGURATION
# ==================================================

default_model_path = (
    ROOT_DIR / "runs" / "detect" / "model" /
    "training" / "road_damage_yolov8n-4" /
    "weights" / "best.pt"
)

configured_model_path = os.getenv("MODEL_PATH", "").strip()

if configured_model_path:
    MODEL_PATH = Path(configured_model_path)

    if not MODEL_PATH.is_absolute():
        MODEL_PATH = BACKEND_DIR / MODEL_PATH
else:
    MODEL_PATH = default_model_path

MODEL_PATH = MODEL_PATH.resolve()


# ==================================================
# 3. FLASK APPLICATION
# ==================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "")

if not app.config["SECRET_KEY"]:
    raise RuntimeError("SECRET_KEY is missing from backend/.env")

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Enable HTTPS cookies when deployed behind HTTPS.
app.config["SESSION_COOKIE_SECURE"] = (
    os.getenv("COOKIE_SECURE", "false").lower() == "true"
)

CORS(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "user_login"


# ==================================================
# 4. LOAD YOLO MODEL
# ==================================================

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


# ==================================================
# 5. MONGODB CONNECTION
# ==================================================

mongo_client = None
mongo_collection = None
users_collection = None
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

        users_collection = db["users"]

        # Unique username index.
        users_collection.create_index("username", unique=True)

        print("MongoDB connected successfully!")

    except Exception as exc:
        mongo_error = str(exc)
        mongo_collection = None
        users_collection = None
        print("MongoDB connection error:", mongo_error)

else:
    mongo_error = "MONGO_URI is not configured"
    print(mongo_error)


# ==================================================
# 6. USER AUTHENTICATION
# ==================================================

class User(UserMixin):

    def __init__(self, document):
        self.id = str(document["_id"])
        self.username = document["username"]
        self.role = document["role"]


@login_manager.user_loader
def load_user(user_id):

    if users_collection is None:
        return None

    try:
        document = users_collection.find_one({
            "_id": ObjectId(user_id)
        })
    except (InvalidId, TypeError):
        return None

    return User(document) if document else None


def role_required(role):

    def decorator(function):

        @wraps(function)
        @login_required
        def wrapper(*args, **kwargs):

            if current_user.role != role:
                return jsonify({
                    "error": "You do not have permission to access this page."
                }), 403

            return function(*args, **kwargs)

        return wrapper

    return decorator


def create_default_admin():

    if users_collection is None:
        print("Admin not created: MongoDB unavailable.")
        return

    username = os.getenv("ADMIN_USERNAME", "").strip()
    password = os.getenv("ADMIN_PASSWORD", "")

    if not username or not password:
        print("Admin credentials are missing from .env")
        return

    existing = users_collection.find_one({
        "username": username
    })

    if existing:
        if existing.get("role") == "admin":
            print("Admin account already exists.")
        else:
            print("Admin username already belongs to a user account.")
        return

    users_collection.insert_one({
        "username": username,
        "password_hash": generate_password_hash(password),
        "role": "admin",
        "created_at": datetime.now(timezone.utc),
        "active": True
    })

    print("Default Admin account created successfully.")


# ==================================================
# 7. AUTHENTICATION ROUTES
# ==================================================

@app.get("/")
def index():

    if not current_user.is_authenticated:
        return redirect(url_for("user_login"))

    if current_user.role == "admin":
        return redirect(url_for("admin_dashboard"))

    return redirect(url_for("user_dashboard"))


@app.route("/user/login", methods=["GET", "POST"])
def user_login():

    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = (
            users_collection.find_one({
                "username": username,
                "role": "user",
                "active": {"$ne": False}
            })
            if users_collection is not None else None
        )

        if user and check_password_hash(
            user.get("password_hash", ""), password
        ):
            login_user(User(user))
            return redirect(url_for("user_dashboard"))

        flash("Invalid user username or password.", "error")

    return render_template("login.html", login_type="user")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():

    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = (
            users_collection.find_one({
                "username": username,
                "role": "admin",
                "active": {"$ne": False}
            })
            if users_collection is not None else None
        )

        if user and check_password_hash(
            user.get("password_hash", ""), password
        ):
            login_user(User(user))
            return redirect(url_for("admin_dashboard"))

        flash("Invalid admin username or password.", "error")

    return render_template("login.html", login_type="admin")


@app.route("/register", methods=["GET", "POST"])
def register():

    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(username) < 3 or len(username) > 50:
            flash("Username must contain 3 to 50 characters.", "error")

        elif not username.replace("_", "").isalnum():
            flash("Use only letters, numbers and underscores in username.", "error")

        elif len(password) < 8:
            flash("Password must contain at least 8 characters.", "error")

        elif password != confirm_password:
            flash("Passwords do not match.", "error")

        elif users_collection is None:
            flash("Database connection is unavailable.", "error")

        elif users_collection.find_one({"username": username}):
            flash("Username already exists.", "error")

        else:
            try:
                users_collection.insert_one({
                    "username": username,
                    "password_hash": generate_password_hash(password),
                    "role": "user",
                    "created_at": datetime.now(timezone.utc),
                    "active": True
                })

                flash("Registration successful. Please log in.", "success")
                return redirect(url_for("user_login"))

            except PyMongoError:
                flash("Could not create account. Try another username.", "error")

    return render_template("register.html")


@app.get("/logout")
@login_required
def logout():

    logout_user()
    return redirect(url_for("user_login"))


# ==================================================
# 8. ROLE-BASED DASHBOARDS
# ==================================================

@app.get("/user/dashboard")
@role_required("user")
def user_dashboard():

    return render_template("user_dashboard.html")


@app.get("/admin/dashboard")
@role_required("admin")
def admin_dashboard():

    return render_template("admin_dashboard.html")


@app.get("/admin/users")
@role_required("admin")
def admin_users():

    return redirect(url_for("admin_dashboard") + "#users")


@app.get("/admin/predictions")
@role_required("admin")
def admin_predictions():

    return redirect(url_for("admin_dashboard") + "#predictions")


@app.get("/reports")
@login_required
def reports_page():

    return render_template("reports.html")


# ==================================================
# 9. HELPER FUNCTIONS
# ==================================================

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


def user_record_query():

    # Admin can see all records.
    if current_user.role == "admin":
        return {}

    # Users can see only records created under their account.
    return {"user_id": current_user.id}


def can_access_image(filename, field_name):

    if mongo_collection is None:
        return False

    record = mongo_collection.find_one({
        field_name: filename,
        **user_record_query()
    })

    return record is not None


def normalize_datetime(value):

    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError:
            return None

    if not isinstance(value, datetime):
        return None

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def get_record_datetime(record):

    return normalize_datetime(
        record.get("created_at") or record.get("date")
    )


def get_record_detections(record):

    detections = record.get("detections", [])

    if not isinstance(detections, list):
        return []

    return [
        item for item in detections
        if isinstance(item, dict)
    ]


def get_max_confidence(detections):

    values = []

    for item in detections:
        confidence = item.get("confidence")

        if isinstance(confidence, (int, float)):
            values.append(float(confidence))

    return max(values) if values else 0


# ==================================================
# 10. HEALTH CHECK API
# ==================================================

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


# ==================================================
# 11. ROAD DAMAGE PREDICTION API
# ==================================================

@app.post("/api/predict")
@login_required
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
        return jsonify({"error": "No image selected"}), 400

    if not allowed_file(image_file.filename):
        return jsonify({
            "error": "Only JPG, JPEG and PNG images are allowed"
        }), 400

    safe_name = secure_filename(image_file.filename)

    if not safe_name:
        return jsonify({"error": "Invalid image filename"}), 400

    unique_id = uuid.uuid4().hex
    saved_name = f"{unique_id}_{safe_name}"
    annotated_name = f"{unique_id}_annotated.jpg"

    image_path = UPLOAD_DIR / saved_name
    annotated_path = PREDICTION_DIR / annotated_name

    try:
        image_file.save(image_path)

        image = cv2.imread(str(image_path))

        if image is None:
            image_path.unlink(missing_ok=True)
            return jsonify({"error": "Invalid or unreadable image"}), 400

        results = model.predict(
            source=str(image_path),
            conf=CONFIDENCE,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        detections = [
            serialize_detection(box, result.names)
            for box in result.boxes
        ] if result.boxes is not None else []

        annotated = result.plot()

        if not cv2.imwrite(str(annotated_path), annotated):
            raise RuntimeError("Could not save annotated image")

        created_at = datetime.now(timezone.utc)

        location = request.form.get("location", "").strip() or None

        record = {
            "user_id": current_user.id,
            "username": current_user.username,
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
            current_mongo_error = mongo_error or "MongoDB is not connected"

        return jsonify({
            "message": "Prediction completed successfully",
            "prediction_id": record_id,
            "filename": saved_name,
            "image_url": f"/api/uploads/{saved_name}",
            "original_image_url": f"/api/uploads/{saved_name}",
            "annotated_image_url": f"/api/predictions/{annotated_name}",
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

        traceback.print_exc()

        return jsonify({
            "error": "Prediction failed",
            "details": str(exc)
        }), 500


# ==================================================
# 12. ORIGINAL AND ANNOTATED IMAGE ACCESS
# ==================================================

@app.get("/api/uploads/<path:filename>")
@login_required
def uploaded_image(filename):

    if not can_access_image(filename, "image_filename"):
        return jsonify({"error": "Image not found or access denied"}), 404

    return send_from_directory(UPLOAD_DIR, filename)


@app.get("/api/predictions/<path:filename>")
@login_required
def annotated_image(filename):

    if not can_access_image(filename, "annotated_filename"):
        return jsonify({"error": "Image not found or access denied"}), 404

    return send_from_directory(PREDICTION_DIR, filename)


# ==================================================
# 13. PREDICTION HISTORY API
# ==================================================

@app.get("/api/history")
@login_required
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
            mongo_collection.find(user_record_query())
            .sort("created_at", -1)
            .limit(limit)
        )

        output = []

        for item in records:

            created_at = get_record_datetime(item)
            detections = get_record_detections(item)

            damage_types = list(dict.fromkeys(
                detection.get("damage_type")
                for detection in detections
                if detection.get("damage_type")
            ))

            confidence = get_max_confidence(detections)

            output.append({
                "id": str(item["_id"]),
                "image_filename": item.get("image_filename"),
                "annotated_filename": item.get("annotated_filename"),

                "image_url": (
                    f"/api/uploads/{item['image_filename']}"
                    if item.get("image_filename") else None
                ),

                "annotated_image_url": (
                    f"/api/predictions/{item['annotated_filename']}"
                    if item.get("annotated_filename") else None
                ),

                "created_at": (
                    created_at.isoformat() if created_at else None
                ),

                "date": (
                    created_at.isoformat() if created_at else None
                ),

                "detection_count": len(detections),
                "detections": detections,
                "location": item.get("location"),
                "damage_type": (
                    ", ".join(damage_types)
                    if damage_types else "No Damage Detected"
                ),
                "confidence": confidence,

                "status": item.get("status") or (
                    "Detected" if detections else "No Damage Detected"
                )
            })

        return jsonify({
            "count": len(output),
            "history": output,
            "records": output
        }), 200

    except Exception as exc:
        return jsonify({
            "error": "Could not retrieve prediction history",
            "details": str(exc)
        }), 500


# ==================================================
# 14. REPORT FILTERING
# ==================================================

def get_report_records():

    if mongo_collection is None:
        raise RuntimeError("MongoDB is not connected")

    return list(
        mongo_collection.find(user_record_query())
        .sort("created_at", -1)
    )


def get_detection_details(records):

    all_detections = []

    for record in records:

        created_at = get_record_datetime(record)

        for detection in get_record_detections(record):

            all_detections.append({
                "image_filename": record.get("image_filename"),
                "damage_type": detection.get("damage_type", "Unknown"),
                "confidence": detection.get("confidence"),
                "location": record.get("location") or "Unknown",
                "created_at": created_at
            })

    return all_detections


def filter_report_records(records):

    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    location = request.args.get("location", "").strip()

    start = None
    end = None

    try:
        if start_date:
            start = datetime.strptime(
                start_date, "%Y-%m-%d"
            ).replace(tzinfo=timezone.utc)

        if end_date:
            end = (
                datetime.strptime(
                    end_date, "%Y-%m-%d"
                ).replace(tzinfo=timezone.utc)
                + timedelta(days=1)
            )

        if start and end and start >= end:
            return []

    except ValueError:
        return []

    filtered = []

    for record in records:

        created_at = get_record_datetime(record)

        if created_at is None:
            continue

        if start and created_at < start:
            continue

        if end and created_at >= end:
            continue

        if location:
            record_location = str(record.get("location") or "")

            if location.casefold() not in record_location.casefold():
                continue

        filtered.append(record)

    return filtered


# ==================================================
# 15. ANALYTICS API
# ==================================================

@app.get("/api/analytics")
@login_required
def analytics_api():

    if mongo_collection is None:
        return jsonify({"error": "MongoDB is not connected"}), 503

    try:
        records = filter_report_records(get_report_records())
        detections = get_detection_details(records)

        class_counts = Counter(
            item["damage_type"] for item in detections
        )

        daily_counts = Counter()
        location_counts = Counter()
        confidence_values = []

        for item in detections:

            created_at = item.get("created_at")

            if created_at:
                daily_counts[created_at.strftime("%Y-%m-%d")] += 1

            location_counts[item["location"]] += 1

            confidence = item.get("confidence")

            if isinstance(confidence, (int, float)):
                confidence_values.append(float(confidence))

        total_images = len(records)

        damaged_images = sum(
            1 for record in records
            if get_record_detections(record)
        )

        no_damage_images = total_images - damaged_images

        average_confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values else 0
        )

        return jsonify({
            "total_images": total_images,
            "damaged_images": damaged_images,
            "no_damage_images": no_damage_images,
            "total_detections": len(detections),

            "average_confidence": round(
                average_confidence * 100, 2
            ),

            "damage_by_class": [
                {"class_name": name, "count": count}
                for name, count in class_counts.items()
            ],

            "daily_trend": [
                {"date": date, "count": count}
                for date, count in sorted(daily_counts.items())
            ],

            "by_location": [
                {"location": name, "count": count}
                for name, count in location_counts.items()
            ]

        }), 200

    except Exception as exc:
        traceback.print_exc()

        return jsonify({
            "error": "Could not generate analytics",
            "details": str(exc)
        }), 500


# ==================================================
# 16. REPORT RECORDS API
# ==================================================

@app.get("/api/reports")
@login_required
def reports_api():

    if mongo_collection is None:
        return jsonify({"error": "MongoDB is not connected"}), 503

    try:
        records = filter_report_records(get_report_records())

        output = []

        for record in records:

            detections = get_record_detections(record)
            created_at = get_record_datetime(record)

            output.append({
                "image_filename": record.get("image_filename"),

                "image_url": (
                    f"/api/uploads/{record['image_filename']}"
                    if record.get("image_filename") else None
                ),

                "date": created_at.isoformat() if created_at else None,
                "created_at": created_at.isoformat() if created_at else None,

                "location": record.get("location") or "Unknown",
                "detection_count": len(detections),

                "confidence": get_max_confidence(detections),

                "damage_types": list(dict.fromkeys(
                    item.get("damage_type", "Unknown")
                    for item in detections
                )),

                "status": (
                    "Detected" if detections else "No Damage Detected"
                )
            })

        return jsonify({
            "count": len(output),
            "reports": output
        }), 200

    except Exception as exc:
        return jsonify({
            "error": "Could not retrieve reports",
            "details": str(exc)
        }), 500


# ==================================================
# 17. CSV EXPORT
# ==================================================

@app.get("/api/reports/export/csv")
@login_required
def export_csv():

    if mongo_collection is None:
        return jsonify({"error": "MongoDB is not connected"}), 503

    try:
        records = filter_report_records(get_report_records())

        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "Image Filename",
            "Damage Type",
            "Confidence (%)",
            "Location",
            "Date"
        ])

        for record in records:

            detections = get_record_detections(record)
            created_at = get_record_datetime(record)

            date_value = created_at.isoformat() if created_at else ""

            if not detections:
                writer.writerow([
                    record.get("image_filename", ""),
                    "No Damage Detected",
                    "",
                    record.get("location") or "Unknown",
                    date_value
                ])
                continue

            for detection in detections:

                confidence = detection.get("confidence")

                confidence_percent = (
                    round(confidence * 100, 2)
                    if isinstance(confidence, (int, float))
                    else ""
                )

                writer.writerow([
                    record.get("image_filename", ""),
                    detection.get("damage_type", "Unknown"),
                    confidence_percent,
                    record.get("location") or "Unknown",
                    date_value
                ])

        response = make_response("\ufeff" + output.getvalue())

        response.headers["Content-Type"] = "text/csv; charset=utf-8"
        response.headers["Content-Disposition"] = (
            "attachment; filename=road_damage_report.csv"
        )

        return response

    except Exception as exc:
        return jsonify({
            "error": "CSV export failed",
            "details": str(exc)
        }), 500


# ==================================================
# 18. PDF EXPORT
# ==================================================

@app.get("/api/reports/export/pdf")
@login_required
def export_pdf():

    if mongo_collection is None:
        return jsonify({"error": "MongoDB is not connected"}), 503

    try:
        records = filter_report_records(get_report_records())
        detections = get_detection_details(records)

        total_images = len(records)

        damaged_images = sum(
            1 for record in records
            if get_record_detections(record)
        )

        no_damage_images = total_images - damaged_images
        total_detections = len(detections)

        confidence_values = [
            item["confidence"]
            for item in detections
            if isinstance(item.get("confidence"), (int, float))
        ]

        average_confidence = (
            sum(confidence_values) / len(confidence_values) * 100
            if confidence_values else 0
        )

        buffer = io.BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=landscape(A4),
            rightMargin=30,
            leftMargin=30,
            topMargin=30,
            bottomMargin=30
        )

        styles = getSampleStyleSheet()
        elements = []

        report_title = (
            "RoadGuard AI - Admin Road Damage Report"
            if current_user.role == "admin"
            else "RoadGuard AI - My Road Damage Report"
        )

        elements.append(Paragraph(report_title, styles["Title"]))
        elements.append(Spacer(1, 12))

        elements.append(Paragraph(
            f"Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            styles["Normal"]
        ))

        elements.append(Paragraph(
            f"Account: {current_user.username}",
            styles["Normal"]
        ))

        elements.append(Spacer(1, 15))

        summary_data = [
            [
                "Total Images", "Damaged Images",
                "No Damage Images", "Total Detections",
                "Average Confidence"
            ],
            [
                str(total_images),
                str(damaged_images),
                str(no_damage_images),
                str(total_detections),
                f"{average_confidence:.2f}%"
            ]
        ]

        summary_table = Table(summary_data, repeatRows=1)

        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243b55")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 8)
        ]))

        elements.append(summary_table)
        elements.append(Spacer(1, 20))

        elements.append(Paragraph(
            "Detection Details",
            styles["Heading2"]
        ))

        table_data = [[
            "Image", "Damage Type", "Confidence", "Location", "Date"
        ]]

        for item in detections:

            created_at = item.get("created_at")
            date_value = (
                created_at.strftime("%Y-%m-%d %H:%M")
                if created_at else "Unknown"
            )

            confidence = item.get("confidence")

            confidence_value = (
                f"{confidence * 100:.2f}%"
                if isinstance(confidence, (int, float))
                else "N/A"
            )

            table_data.append([
                str(item.get("image_filename") or "Unknown"),
                str(item.get("damage_type") or "Unknown"),
                confidence_value,
                str(item.get("location") or "Unknown"),
                date_value
            ])

        if not detections:
            table_data.append([
                "-", "No detections", "-", "-", "-"
            ])

        details_table = Table(table_data, repeatRows=1)

        details_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243b55")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6)
        ]))

        elements.append(details_table)
        document.build(elements)

        buffer.seek(0)

        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name="road_damage_report.pdf"
        )

    except Exception as exc:
        return jsonify({
            "error": "PDF export failed",
            "details": str(exc)
        }), 500


# ==================================================
# 19. ADMIN MANAGEMENT APIs
# ==================================================

@app.get("/api/admin/users")
@role_required("admin")
def admin_users_api():

    if users_collection is None:
        return jsonify({"error": "MongoDB is not connected"}), 503

    users = list(
        users_collection.find(
            {},
            {
                "username": 1,
                "role": 1,
                "created_at": 1,
                "active": 1
            }
        ).sort("created_at", -1)
    )

    output = []

    for user in users:
        created_at = normalize_datetime(user.get("created_at"))

        output.append({
            "id": str(user["_id"]),
            "username": user.get("username"),
            "role": user.get("role"),
            "created_at": created_at.isoformat() if created_at else None,
            "active": user.get("active", True)
        })

    return jsonify({
        "count": len(output),
        "users": output
    }), 200


@app.get("/api/admin/predictions")
@role_required("admin")
def admin_predictions_api():

    if mongo_collection is None:
        return jsonify({"error": "MongoDB is not connected"}), 503

    records = list(
        mongo_collection.find()
        .sort("created_at", -1)
        .limit(100)
    )

    output = []

    for record in records:

        created_at = get_record_datetime(record)
        detections = get_record_detections(record)

        output.append({
            "id": str(record["_id"]),
            "username": record.get("username", "Legacy record"),
            "image_filename": record.get("image_filename"),
            "created_at": created_at.isoformat() if created_at else None,
            "location": record.get("location") or "Unknown",
            "detection_count": len(detections),
            "damage_types": list(dict.fromkeys(
                item.get("damage_type", "Unknown")
                for item in detections
            ))
        })

    return jsonify({
        "count": len(output),
        "predictions": output
    }), 200


# ==================================================
# 20. UPLOAD SIZE ERROR
# ==================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit"
    }), 413


# ==================================================
# 21. START FLASK SERVER
# ==================================================

if __name__ == "__main__":

    print("\n-----------------------------------")
    print(" ROADGUARD AI - ROAD DAMAGE SYSTEM")
    print("-----------------------------------")
    print("Model loaded:", model is not None)
    print("MongoDB connected:", mongo_collection is not None)

    create_default_admin()

    print("User Login: http://127.0.0.1:5000/user/login")
    print("Admin Login: http://127.0.0.1:5000/admin/login")
    print("Registration: http://127.0.0.1:5000/register")
    print("-----------------------------------\n")

    app.run(
        host="127.0.0.1",
        port=PORT,
        debug=DEBUG
    )
