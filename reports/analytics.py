
from datetime import datetime, date, time
from urllib.parse import quote


def parse_date(value):
    """Convert MongoDB dates or date strings into datetime."""
    if isinstance(value, datetime):
        return value

    if isinstance(value, date):
        return datetime.combine(value, time.min)

    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    return None


def get_record_date(document):
    return (
        parse_date(document.get("created_at"))
        or parse_date(document.get("date"))
        or parse_date(document.get("timestamp"))
    )


def get_detections(document):
    """
    Read detections from either:
    1. detections: [{class_name, confidence}, ...]
    2. A single damage_type/confidence record.
    """
    detections = document.get("detections")

    if isinstance(detections, list):
        return [
            item for item in detections
            if isinstance(item, dict)
        ]

    detection_count = document.get("detection_count", 0)

    try:
        detection_count = int(detection_count or 0)
    except (TypeError, ValueError):
        detection_count = 0

    damage_type = document.get("damage_type")

    if damage_type and str(damage_type).lower() not in {
        "none", "no damage", "no_damage", "unknown"
    }:
        return [{
            "class_name": damage_type,
            "confidence": document.get("confidence")
        }]

    # Do not invent individual detections from a count alone.
    return []


def normalize_record(document):
    """Convert a MongoDB document into a consistent report record."""
    detections = get_detections(document)

    filename = (
        document.get("image_filename")
        or document.get("filename")
        or ""
    )

    image_url = document.get("image_url")

    if not image_url and filename:
        image_url = "/api/uploads/" + quote(str(filename))

    damage_names = []

    for detection in detections:
        name = (
            detection.get("class_name")
            or detection.get("class")
            or detection.get("damage_type")
            or "Unknown"
        )
        damage_names.append(str(name))

    status = "Detected" if detections else "No Damage"

    record_date = get_record_date(document)

    return {
        "id": str(document.get("_id", "")),
        "image_filename": str(filename),
        "image_url": image_url or "",
        "damage_type": ", ".join(damage_names) if damage_names else "No damage",
        "confidence": (
            detections[0].get("confidence")
            if len(detections) == 1
            else document.get("confidence")
        ),
        "location": str(document.get("location") or "Unknown"),
        "date": record_date.isoformat() if record_date else None,
        "status": status,
        "detections": detections
    }


def get_filtered_records(collection, start_date=None,
                         end_date=None, location=None):
    """Read prediction documents and apply report filters."""
    records = []

    start = parse_date(start_date) if start_date else None
    end = parse_date(end_date) if end_date else None

    if end:
        # Include the complete selected end date.
        end = end.replace(hour=23, minute=59, second=59, microsecond=999999)

    cursor = collection.find({}).sort("_id", -1)

    for document in cursor:
        # Exclude records explicitly marked as test data.
        if document.get("is_test") is True:
            continue

        record = normalize_record(document)
        record_date = parse_date(record["date"])

        if start and (not record_date or record_date < start):
            continue

        if end and (not record_date or record_date > end):
            continue

        if location and location.lower() not in record["location"].lower():
            continue

        records.append(record)

    return records


def build_analytics(collection, start_date=None,
                    end_date=None, location=None):
    """Calculate statistics and chart data from prediction records."""
    records = get_filtered_records(
        collection,
        start_date,
        end_date,
        location
    )

    total_images = len(records)
    damaged_images = 0
    total_detections = 0
    confidence_values = []

    class_counts = {}
    daily_counts = {}
    location_counts = {}

    for record in records:
        detections = record["detections"]

        if detections:
            damaged_images += 1

        total_detections += len(detections)

        for detection in detections:
            class_name = (
                detection.get("class_name")
                or detection.get("class")
                or detection.get("damage_type")
                or "Unknown"
            )

            class_counts[str(class_name)] = (
                class_counts.get(str(class_name), 0) + 1
            )

            confidence = detection.get("confidence")

            if confidence is not None:
                try:
                    confidence = float(confidence)

                    # Accept confidence values expressed as 0–1 or 0–100.
                    if confidence > 1:
                        confidence /= 100

                    if 0 <= confidence <= 1:
                        confidence_values.append(confidence)
                except (TypeError, ValueError):
                    pass

        if record["date"]:
            day = record["date"][:10]
            daily_counts[day] = daily_counts.get(day, 0) + 1

        loc = record["location"]
        location_counts[loc] = location_counts.get(loc, 0) + 1

    average_confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values else None
    )

    return {
        "total_images": total_images,
        "damaged_images": damaged_images,
        "no_damage_images": total_images - damaged_images,
        "total_detections": total_detections,
        "average_confidence": average_confidence,
        "damage_by_class": [
            {"class_name": name, "count": count}
            for name, count in sorted(class_counts.items())
        ],
        "daily_trend": [
            {"date": day, "count": count}
            for day, count in sorted(daily_counts.items())
        ],
        "by_location": [
            {"location": name, "count": count}
            for name, count in sorted(location_counts.items())
        ]
    }
