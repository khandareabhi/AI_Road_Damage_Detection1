
// ==========================================
// ROADGUARD AI - REPORTS & ANALYTICS
// ==========================================

const API = "";

let damageClassChart = null;
let imageStatusChart = null;
let dailyTrendChart = null;
let locationChart = null;

document.addEventListener("DOMContentLoaded", () => {

    // DOM elements
    const totalImages = document.getElementById("totalImages");
    const damagedImages = document.getElementById("damagedImages");
    const noDamageImages = document.getElementById("noDamageImages");
    const totalDetections = document.getElementById("totalDetections");
    const averageConfidence = document.getElementById("averageConfidence");

    const reportsTableBody = document.getElementById("reportsTableBody");
    const recordCount = document.getElementById("recordCount");

    const loadingMessage = document.getElementById("loadingMessage");
    const errorMessage = document.getElementById("errorMessage");

    const startDate = document.getElementById("startDate");
    const endDate = document.getElementById("endDate");
    const locationFilter = document.getElementById("locationFilter");

    // Build filter parameters
    function getFilterParams() {
        const params = new URLSearchParams();

        if (startDate.value) params.set("start_date", startDate.value);
        if (endDate.value) params.set("end_date", endDate.value);

        if (locationFilter.value.trim()) {
            params.set("location", locationFilter.value.trim());
        }

        return params.toString();
    }

    // API request
    async function fetchAPI(url) {
        const response = await fetch(url);

        if (!response.ok) {
            throw new Error(`Request failed: ${response.status}`);
        }

        return await response.json();
    }

    // Error handling
    function showError(message) {
        errorMessage.textContent = message;
        errorMessage.hidden = false;
    }

    function hideError() {
        errorMessage.textContent = "";
        errorMessage.hidden = true;
    }

    // Create chart safely
    function createChart(canvasId, oldChart, config) {
        const canvas = document.getElementById(canvasId);

        if (!canvas) {
            console.error("Chart canvas not found:", canvasId);
            return oldChart;
        }

        if (typeof Chart === "undefined") {
            throw new Error("Chart.js library is not loaded.");
        }

        if (oldChart) oldChart.destroy();

        return new Chart(canvas, config);
    }

    // Damage class chart
    function createDamageClassChart(data) {
        damageClassChart = createChart("damageClassChart", damageClassChart, {
            type: "bar",
            data: {
                labels: data.map(item => item.class_name),
                datasets: [{
                    label: "Damage Detections",
                    data: data.map(item => item.count),
                    backgroundColor: "#3b82f6",
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { beginAtZero: true, ticks: { precision: 0 } }
                }
            }
        });
    }

    // Image status chart
    function createImageStatusChart(damaged, noDamage) {
        imageStatusChart = createChart("imageStatusChart", imageStatusChart, {
            type: "doughnut",
            data: {
                labels: ["With Damage", "No Damage"],
                datasets: [{
                    data: [damaged, noDamage],
                    backgroundColor: ["#ef4444", "#22c55e"],
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false
            }
        });
    }

    // Daily trend chart
    function createDailyTrendChart(data) {
        dailyTrendChart = createChart("dailyTrendChart", dailyTrendChart, {
            type: "line",
            data: {
                labels: data.map(item => item.date),
                datasets: [{
                    label: "Damage Detections",
                    data: data.map(item => item.count),
                    borderColor: "#2563eb",
                    backgroundColor: "rgba(37, 99, 235, 0.12)",
                    fill: true,
                    tension: 0.3
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true, ticks: { precision: 0 } }
                }
            }
        });
    }

    // Location chart
    function createLocationChart(data) {
        locationChart = createChart("locationChart", locationChart, {
            type: "bar",
            data: {
                labels: data.map(item => item.location),
                datasets: [{
                    label: "Prediction Records",
                    data: data.map(item => item.count),
                    backgroundColor: "#8b5cf6",
                    borderRadius: 6
                }]
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { beginAtZero: true, ticks: { precision: 0 } }
                }
            }
        });
    }

    // Load analytics
    async function loadAnalytics() {
        const query = getFilterParams();
        const data = await fetchAPI(
            `${API}/api/analytics${query ? "?" + query : ""}`
        );

        totalImages.textContent = data.total_images ?? 0;
        damagedImages.textContent = data.damaged_images ?? 0;
        noDamageImages.textContent = data.no_damage_images ?? 0;
        totalDetections.textContent = data.total_detections ?? 0;

        averageConfidence.textContent =
            `${data.average_confidence ?? 0}%`;

        createDamageClassChart(data.damage_by_class || []);
        createImageStatusChart(
            data.damaged_images || 0,
            data.no_damage_images || 0
        );
        createDailyTrendChart(data.daily_trend || []);
        createLocationChart(data.by_location || []);
    }

    // Load prediction history
    async function loadReports() {
        const query = getFilterParams();
        const data = await fetchAPI(
            `${API}/api/reports${query ? "?" + query : ""}`
        );

        const reports = data.reports || [];

        recordCount.textContent = `${reports.length} records`;
        reportsTableBody.innerHTML = "";

        if (reports.length === 0) {
            reportsTableBody.innerHTML = `
                <tr>
                    <td colspan="6" class="empty-cell">
                        No prediction records found.
                    </td>
                </tr>`;
            return;
        }

        reports.forEach(record => {
            const row = document.createElement("tr");

            const imageCell = document.createElement("td");

            if (record.image_url) {
                const image = document.createElement("img");
                image.src = record.image_url;
                image.alt = "Road image";
                image.width = 65;
                image.loading = "lazy";
                imageCell.appendChild(image);
            } else {
                imageCell.textContent = record.image_filename || "Unknown";
            }

            const damageCell = document.createElement("td");
            damageCell.textContent =
                (record.damage_types || []).join(", ") || "No Damage Detected";

            const confidenceCell = document.createElement("td");
            confidenceCell.textContent = "—";

            const locationCell = document.createElement("td");
            locationCell.textContent = record.location || "Unknown";

            const dateCell = document.createElement("td");
            dateCell.textContent = record.date
                ? new Date(record.date).toLocaleString("en-IN")
                : "Unknown";

            const statusCell = document.createElement("td");
            statusCell.textContent = record.status || "Unknown";

            row.append(
                imageCell,
                damageCell,
                confidenceCell,
                locationCell,
                dateCell,
                statusCell
            );

            reportsTableBody.appendChild(row);
        });
    }

    // Refresh page data
    async function refreshReports() {
        loadingMessage.hidden = false;
        hideError();

        const results = await Promise.allSettled([
            loadAnalytics(),
            loadReports()
        ]);

        const errors = results
            .filter(result => result.status === "rejected")
            .map(result => result.reason.message);

        if (errors.length) {
            showError(errors.join(" | "));
        }

        loadingMessage.hidden = true;
    }

    // Apply filters
    document.getElementById("applyFilters").addEventListener("click", () => {
        if (
            startDate.value &&
            endDate.value &&
            startDate.value > endDate.value
        ) {
            showError("Start date cannot be after end date.");
            return;
        }

        refreshReports();
    });

    // Reset filters
    document.getElementById("resetFilters").addEventListener("click", () => {
        startDate.value = "";
        endDate.value = "";
        locationFilter.value = "";
        refreshReports();
    });

    // CSV export
    document.getElementById("csvBtn").addEventListener("click", () => {
        const query = getFilterParams();
        window.location.href =
            `${API}/api/reports/export/csv${query ? "?" + query : ""}`;
    });

    // PDF export
    document.getElementById("pdfBtn").addEventListener("click", () => {
        const query = getFilterParams();
        window.location.href =
            `${API}/api/reports/export/pdf${query ? "?" + query : ""}`;
    });

    // Initial load
    refreshReports();

});
