
// ==========================================
// ROADGUARD AI - ADMIN DASHBOARD
// ==========================================

const API = "";

// Safely fetch JSON from Flask
async function fetchAPI(url) {
    const response = await fetch(url, {
        method: "GET",
        credentials: "same-origin",
        headers: {
            "Accept": "application/json"
        }
    });

    const text = await response.text();

    let data;

    try {
        data = JSON.parse(text);
    } catch {
        throw new Error(
            `${url} returned HTML instead of JSON. HTTP ${response.status}. Check the Flask route.`
        );
    }

    if (!response.ok) {
        throw new Error(data.error || data.message || `HTTP ${response.status}`);
    }

    return data;
}

// Extract records from different possible API response formats
function getRecords(data, keys) {
    if (Array.isArray(data)) return data;

    for (const key of keys) {
        if (Array.isArray(data[key])) {
            return data[key];
        }
    }

    return [];
}

// Update dashboard value
function setValue(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}

// Show error
function showError(message) {
    const error = document.getElementById("adminError");

    if (error) {
        error.textContent = message;
        error.hidden = false;
    }

    console.error("Admin Dashboard:", message);
}

// Format confidence
function formatConfidence(value) {
    const number = Number(value);

    if (!Number.isFinite(number)) return "0.00%";

    return (number <= 1 ? number * 100 : number).toFixed(2) + "%";
}

// ==========================================
// LOAD REGISTERED USERS
// ==========================================

async function loadAdminUsers() {
    const table = document.getElementById("usersTable");

    try {
        const data = await fetchAPI(`${API}/api/admin/users`);

        console.log("Admin Users:", data);

        const users = getRecords(data, [
            "users",
            "records",
            "results"
        ]);

        // Total registered users
        setValue("totalUsers", users.length);

        table.replaceChildren();

        if (users.length === 0) {
            const row = table.insertRow();
            const cell = row.insertCell();

            cell.colSpan = 4;
            cell.textContent = "No registered users found.";

            return;
        }

        users.forEach(user => {
            const row = table.insertRow();

            const username = row.insertCell();
            username.textContent = user.username || user.name || "Unknown";

            const role = row.insertCell();
            role.textContent = user.role || "user";

            const date = row.insertCell();

            const dateValue =
                user.created_at ||
                user.registered_at ||
                user.registration_date;

            date.textContent = dateValue
                ? new Date(dateValue).toLocaleDateString("en-IN")
                : "—";

            const status = row.insertCell();

            status.textContent =
                user.is_active === false ||
                user.active === false ||
                user.status === "inactive"
                    ? "Inactive"
                    : "Active";
        });

    } catch (error) {
        setValue("totalUsers", "Error");

        if (table) {
            table.innerHTML =
                `<tr><td colspan="4">Unable to load users.</td></tr>`;
        }

        showError(error.message);
    }
}

// ==========================================
// LOAD ALL ADMIN PREDICTIONS
// ==========================================

async function loadAdminStatistics() {
    try {
        const data = await fetchAPI(`${API}/api/admin/predictions`);

        console.log("Admin Predictions:", data);

        const records = getRecords(data, [
            "predictions",
            "records",
            "results",
            "history"
        ]);

        // Total images
        setValue("totalImages", records.length);

        let totalDetections = 0;
        let confidenceValues = [];

        records.forEach(record => {

            const detections = Array.isArray(record.detections)
                ? record.detections
                : [];

            // Count detections
            if (Number.isFinite(Number(record.detection_count))) {
                totalDetections += Number(record.detection_count);
            } else if (detections.length > 0) {
                totalDetections += detections.length;
            } else if (Array.isArray(record.damage_types)) {
                totalDetections += record.damage_types.length;
            }

            // Collect individual detection confidence
            detections.forEach(item => {
                const confidence = Number(item.confidence);

                if (Number.isFinite(confidence)) {
                    confidenceValues.push(confidence);
                }
            });

            // Fallback to record-level confidence
            if (detections.length === 0 && record.confidence != null) {
                const confidence = Number(record.confidence);

                if (Number.isFinite(confidence)) {
                    confidenceValues.push(confidence);
                }
            }
        });

        // Total detections
        setValue("totalDetections", totalDetections);

        // Average confidence
        const average = confidenceValues.length
            ? confidenceValues.reduce((sum, value) => sum + value, 0)
                / confidenceValues.length
            : 0;

        setValue("averageConfidence", formatConfidence(average));

    } catch (error) {
        setValue("totalImages", "Error");
        setValue("totalDetections", "Error");
        setValue("averageConfidence", "Error");

        showError(error.message);
    }
}

// ==========================================
// INITIALIZE ADMIN DASHBOARD
// ==========================================

document.addEventListener("DOMContentLoaded", async () => {

    await Promise.all([
        loadAdminUsers(),
        loadAdminStatistics()
    ]);

});
