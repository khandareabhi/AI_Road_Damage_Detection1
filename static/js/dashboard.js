
const API = "";

// HTML elements
const uploadForm = document.getElementById("uploadForm");
const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const predictButton = document.getElementById("predictButton");
const message = document.getElementById("message");

// Select image and preview
imageInput.addEventListener("change", function () {

    const file = this.files[0];

    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {
        alert("Please select a JPG or PNG image.");
        this.value = "";
        imagePreview.hidden = true;
        return;
    }

    imagePreview.src = URL.createObjectURL(file);
    imagePreview.hidden = false;
});

// Backend health
async function checkBackend() {

    const status = document.getElementById("backendStatus");

    try {

        const response = await fetch(`${API}/api/health`);

        if (!response.ok) throw new Error("Backend unavailable");

        const data = await response.json();

        status.textContent = data.model_loaded
            ? "Online"
            : "Model Offline";

    } catch (error) {

        status.textContent = "Offline";
        console.error(error);

    }
}

// Load dashboard statistics
async function loadDashboardStats() {

    try {

        const response = await fetch(`${API}/api/analytics`);

        if (!response.ok) {
            throw new Error("Analytics could not be loaded");
        }

        const data = await response.json();

        // Total predictions
        document.getElementById("totalPredictions").textContent =
            data.total_images ?? 0;

        // Count damage classes
        let potholes = 0;
        let cracks = 0;

        if (Array.isArray(data.damage_by_class)) {

            data.damage_by_class.forEach(item => {

                const damageType = String(item.class_name || "").toUpperCase();
                const count = Number(item.count) || 0;

                // YOLO D40 = pothole
                if (damageType === "D40" || damageType.includes("POTHOLE")) {
                    potholes += count;
                }

                // YOLO crack classes
                if (["D00", "D01", "D10", "D11"].includes(damageType) ||
                    damageType.includes("CRACK")) {
                    cracks += count;
                }

            });
        }

        document.getElementById("potholeCount").textContent = potholes;

        document.getElementById("crackCount").textContent = cracks;

    } catch (error) {

        console.error("Dashboard statistics error:", error);

    }

}


// Upload image and predict
uploadForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    const file = imageInput.files[0];

    if (!file) {
        message.textContent = "Please select a road image first.";
        return;
    }

    const formData = new FormData();

    formData.append("image", file);

    const location = document.getElementById("locationInput").value;

    if (location) {
        formData.append("location", location);
    }

    predictButton.disabled = true;
    predictButton.textContent = "Processing...";
    message.textContent = "AI is analyzing your road image...";

    try {

        const response = await fetch(`${API}/api/predict`, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        displayPrediction(data);

        message.textContent = "Prediction completed successfully!";

        loadHistory();

    } catch (error) {

        message.textContent = error.message;
        console.error(error);

    } finally {

        predictButton.disabled = false;
        predictButton.innerHTML = '<i class="bi bi-search"></i> Detect Damage';

    }

});

// Display prediction result
function displayPrediction(data) {

    const results = document.getElementById("results");

    results.hidden = false;

    const original = document.getElementById("originalImage");
    const annotated = document.getElementById("annotatedImage");

    const originalUrl = data.original_image_url ||
        (data.filename ? `/api/uploads/${encodeURIComponent(data.filename)}` : "");

    const annotatedUrl = data.annotated_image_url;

    original.src = originalUrl || imagePreview.src;
    annotated.src = annotatedUrl || "";

    const detections = Array.isArray(data.detections)
        ? data.detections
        : [];

    const details = document.getElementById("detectionDetails");

    details.replaceChildren();

    const heading = document.createElement("h3");
    heading.textContent = `Total detections: ${data.detection_count ?? detections.length}`;
    details.appendChild(heading);

    if (detections.length === 0) {

        const p = document.createElement("p");
        p.textContent = "No damage detections returned by the model.";
        details.appendChild(p);

    } else {

        detections.forEach(item => {

            const p = document.createElement("p");

            const label = item.class_name || item.class || item.name || item.damage_type || "Unknown";
            const confidence = Number(item.confidence);

            p.textContent = `${label} – ${
                Number.isFinite(confidence)
                    ? (confidence * 100).toFixed(2) + "%"
                    : "Confidence unavailable"
            }`;

            details.appendChild(p);

        });

    }

    const saved = document.createElement("p");
    saved.textContent = `Saved to MongoDB: ${data.saved_to_mongodb ? "Yes" : "No"}`;
    details.appendChild(saved);

}

// Load prediction history
async function loadHistory() {

    const table = document.getElementById("historyTable");

    try {

        const response = await fetch(`${API}/api/history?limit=20`);

        if (!response.ok) {
            throw new Error("History could not be loaded");
        }

        const data = await response.json();

        const records = Array.isArray(data)
            ? data
            : (data.records || data.history || []);

        table.replaceChildren();

        if (records.length === 0) {

            const row = table.insertRow();
            const cell = row.insertCell();
            cell.colSpan = 5;
            cell.textContent = "No prediction history found.";

            return;
        }

        records.forEach(record => {

            const row = table.insertRow();

            const image = row.insertCell();
            image.textContent = record.image_filename || record.filename || "—";

            const damage = row.insertCell();
            damage.textContent = record.damage_type || "—";

            const confidence = row.insertCell();
            const value = Number(record.confidence);
            confidence.textContent = Number.isFinite(value)
                ? (value * 100).toFixed(2) + "%"
                : "—";

            const location = row.insertCell();
            location.textContent = record.location || "—";

            const date = row.insertCell();

const dateValue = record.created_at || record.date;

date.textContent = dateValue
    ? new Date(dateValue).toLocaleString("en-IN")
    : "—";

        });

    } catch (error) {

        table.replaceChildren();

        const row = table.insertRow();
        const cell = row.insertCell();
        cell.colSpan = 5;
        cell.textContent = error.message;

        console.error(error);

    }

}

// Initialize dashboard
document.addEventListener("DOMContentLoaded", function () {

    checkBackend();

    loadHistory();
     loadDashboardStats();

});
