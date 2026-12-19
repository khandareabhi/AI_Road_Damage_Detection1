# Phase 3 – Flask Backend

This backend connects the trained YOLO model to a Flask API and optionally stores prediction history in MongoDB.

## 1. Expected project structure

Keep the `backend` folder inside your existing `AI_Road_Damage_Detection` project root:

```text
AI_Road_Damage_Detection/
├── runs/
│   └── detect/model/training/road_damage_yolov8n-4/weights/best.pt
└── backend/
    ├── app.py
    ├── .env
    ├── requirements-backend.txt
    ├── uploads/
    └── static/predictions/
```

The default model path in `.env.example` matches the training run shown in your terminal. If your best model is in a different folder, update `MODEL_PATH`.

## 2. Activate your existing virtual environment

Open PowerShell in the project root:

```powershell
.\venv\Scripts\Activate.ps1
cd backend
```

If PowerShell blocks activation, use Command Prompt instead:

```cmd
venv\Scripts\activate.bat
cd backend
```

## 3. Install backend dependencies

From inside the `backend` folder:

```powershell
python -m pip install -r requirements-backend.txt
```

## 4. Configure MongoDB

Copy `.env.example` to `.env` in the `backend` folder. Put your own MongoDB Atlas connection string in `MONGO_URI`. Do not share your real URI or commit `.env` to GitHub.

If MongoDB is not configured yet, the API can still run predictions, but it will not save history. `/api/health` reports the database status.

## 5. Start Flask

From inside `backend`:

```powershell
python app.py
```

Open:

```text
http://127.0.0.1:5000/api/health
```

Check that `model_loaded` is `true`. Check `mongodb_connected` after configuring MongoDB.

## 6. Test prediction with Postman

- Method: `POST`
- URL: `http://127.0.0.1:5000/api/predict`
- Body: `form-data`
- Key: `image`
- Change the key type from Text to File and select a JPG/PNG image.
- Optional text field: `location`

A successful response contains `detections`, `detection_count`, `annotated_image_url`, and `saved_to_mongodb`.

You can open the returned annotated image URL in your browser, for example:

```text
http://127.0.0.1:5000/api/predictions/FILE_NAME_annotated.jpg
```

## 7. Other endpoints

- `GET /` – API welcome response
- `GET /api/health` – model and MongoDB status
- `POST /api/predict` – upload an image and run YOLO
- `GET /api/history?limit=20` – latest saved prediction records (MongoDB required)
- `GET /api/uploads/<filename>` – uploaded original image
- `GET /api/predictions/<filename>` – annotated result image

## Notes

- The model is loaded once when Flask starts, not on every request.
- The confidence threshold defaults to `0.10` because the current model was trained for only one epoch and its validation metrics are still low. This is for pipeline testing, not a production-quality threshold.
- The model's class labels are returned exactly as configured in the trained weights (for example D00, D20, D40).
- This is a local development backend. Add authentication, rate limiting, production server configuration, and stricter file handling before public deployment.
