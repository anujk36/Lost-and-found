# Campus Lost & Found — Smart Item Recovery

An upgraded **YOLOv8-powered** lost-and-found platform for campuses. Users upload a photo, the app auto-detects object labels, and each report becomes immediately searchable by category, location, and confidence.

---

## The Problem

Campus lost and found systems are mostly a noticeboard or a WhatsApp group. Items are described in text with no consistency — "blue bag", "waterbottle", "keys maybe??". Finding a match is manual and slow. This project automates the tagging step using computer vision, making every item immediately searchable by object category.

---

## Features

- **Automatic object detection** with YOLOv8 labels and confidence
- **Adjustable confidence threshold** during reporting
- **Cleaner UI theme** with better visual hierarchy and status chips
- **Stronger report validation** for contact and location fields
- **Smart multi-filter search** by keyword, type, category, and minimum confidence
- **SQLite-backed storage** with zero external database setup
- **CPU-friendly runtime** for laptop and lab machines

---

## Project Structure

```
lost_and_found/
│
├── app.py              # Main Streamlit application
├── detect.py           # Standalone CLI detection utility
├── db.py               # Database inspection and reset utilities
├── requirements.txt    # Python dependencies
├── lost_and_found.db   # SQLite database (auto-created on first run)
└── static/
    └── uploads/        # Uploaded item images (auto-created)
```

---

## Setup & Installation

### Prerequisites

- Python 3.9+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/campus-lost-and-found.git
cd campus-lost-and-found

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

### Windows Quick Start

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

> **Note:** YOLOv8 (`yolov8n.pt`) downloads automatically (~6 MB) on first run.

---

## Usage

### Reporting a Lost or Found Item

1. Go to **Report Item** in the sidebar
2. Upload a photo of the item (JPG, PNG, WEBP)
3. Set a confidence threshold to control detection strictness
4. Review detections and select the relevant object
5. Fill in report type (Lost/Found), description, location, and contact
6. Click **Submit Report** — you receive a unique item ID

### Searching for an Item

1. Go to **Search Items**
2. Search by keyword (e.g. "bottle", "library") — searches description, label, and location
3. Filter by report type, category, and minimum confidence
4. Contact the reporter directly using the displayed contact info

### CLI Detection (optional)

```bash
# Detect objects in any image
python detect.py path/to/image.jpg

# Detect and save annotated image
python detect.py path/to/image.jpg --save
```

### Database Utilities

```bash
python db.py show     # List all reported items
python db.py stats    # Summary: totals, top categories
python db.py reset    # Clear all data and reset database
```

---

## How It Works

```
User uploads photo
        │
        ▼
  YOLOv8n model runs inference
        │
        ▼
  Detected objects returned (label + confidence + bounding box)
        │
        ▼
  User selects the relevant object
        │
        ▼
  Item saved to SQLite with auto-tag (object label)
        │
        ▼
  Searchable immediately by any student
```

YOLOv8 is trained on the COCO dataset and recognises 80 everyday object categories including backpack, bottle, cell phone, laptop, umbrella, handbag, book, and more common campus items.

---

## Tech Stack

| Component | Technology |
|---|---|
| Object detection | YOLOv8n (Ultralytics) |
| Web framework | Streamlit |
| Image processing | OpenCV, Pillow |
| Database | SQLite (via Python `sqlite3`) |
| Language | Python 3.9+ |

---

## Limitations

- Detection quality still depends on lighting, focus, and object visibility
- YOLOv8n prioritises speed over peak accuracy (upgradeable to larger models)
- No user authentication yet (best for trusted campus networks)
- Local file/image storage is not ideal for large multi-campus deployments

---

## Future Improvements

- Similar-image matching for unlabeled or misdetected items
- Email/SMS alerts when a likely match appears
- Admin analytics for peak loss locations and time windows
- Cloud storage + role-based access control

---

## License

MIT License — free to use, modify, and distribute.