import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import sqlite3
import os
import uuid
import re
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "lost_and_found.db")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Campus Lost & Found",
    page_icon="🔍",
    layout="wide",
)

UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Database ──────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS items (
            id          TEXT PRIMARY KEY,
            type        TEXT NOT NULL,          -- 'lost' or 'found'
            label       TEXT NOT NULL,          -- detected object class
            description TEXT,
            location    TEXT,
            contact     TEXT,
            image_path  TEXT,
            confidence  REAL,
            date_posted TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ── YOLO model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    # Keep model resolution deterministic even when app is started from another cwd.
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return YOLO(MODEL_PATH)

# ── Helpers ───────────────────────────────────────────────────────────────────
def detect_objects(image_np, model):
    """Run YOLOv8 and return list of (label, confidence, bbox) tuples."""
    results = model(image_np, verbose=False)[0]
    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        label = results.names[cls_id]
        conf  = float(box.conf[0].item())
        bbox  = box.xyxy[0].tolist()          # [x1,y1,x2,y2]
        detections.append((label, conf, bbox))
    return detections


def apply_theme():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=JetBrains+Mono:wght@500&display=swap');

            :root {
                --brand-bg: #f4f7f9;
                --brand-card: #ffffff;
                --brand-ink: #0d1f2d;
                --brand-accent: #0f766e;
                --brand-accent-soft: #d7f2ef;
                --brand-warn: #be123c;
            }

            .stApp {
                background:
                    radial-gradient(circle at 10% 0%, #d7f2ef 0%, rgba(215, 242, 239, 0) 40%),
                    radial-gradient(circle at 100% 100%, #fde68a 0%, rgba(253, 230, 138, 0) 35%),
                    var(--brand-bg);
                color: var(--brand-ink);
                font-family: 'Sora', sans-serif;
            }

            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
            }

            .stat-card {
                background: var(--brand-card);
                border: 1px solid #dbe6ea;
                border-radius: 14px;
                padding: 0.8rem 1rem;
                box-shadow: 0 6px 24px rgba(13, 31, 45, 0.07);
            }

            .status-chip {
                display: inline-block;
                border-radius: 999px;
                padding: 0.2rem 0.7rem;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.02em;
                margin-right: 0.4rem;
            }

            .status-lost {
                background: #ffe4e6;
                color: #9f1239;
            }

            .status-found {
                background: var(--brand-accent-soft);
                color: #115e59;
            }

            code {
                font-family: 'JetBrains Mono', monospace;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def normalize_query(value):
    return value.strip()


def is_valid_contact(contact):
    contact = contact.strip()
    if len(contact) < 5:
        return False
    email_like = re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", contact)
    phone_like = re.fullmatch(r"[+\d][\d\s().-]{5,}", contact)
    return bool(email_like or phone_like)

def draw_boxes(image_np, detections):
    """Draw bounding boxes + labels on a copy of the image."""
    img = image_np.copy()
    for label, conf, (x1, y1, x2, y2) in detections:
        x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,200,100), 2)
        text = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1-th-8), (x1+tw+4, y1), (0,200,100), -1)
        cv2.putText(img, text, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
    return img

def save_item(item_type, label, description, location, contact, image_path, confidence):
    conn = get_db()
    item_id = str(uuid.uuid4())[:8].upper()
    conn.execute("""
        INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?)
    """, (item_id, item_type, label, description, location,
          contact, image_path, confidence, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()
    return item_id

def search_items(query="", item_type="All", label_filter="All", min_confidence=0.0):
    conn = get_db()
    sql  = "SELECT * FROM items WHERE 1=1"
    params = []
    if item_type != "All":
        sql += " AND type=?"
        params.append(item_type.lower())
    if label_filter != "All":
        sql += " AND label=?"
        params.append(label_filter)
    if query:
        sql += " AND (label LIKE ? OR description LIKE ? OR location LIKE ?)"
        params += [f"%{query}%", f"%{query}%", f"%{query}%"]
    sql += " AND confidence >= ?"
    params.append(float(min_confidence))
    sql += " ORDER BY date_posted DESC"
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return rows

def all_labels():
    conn = get_db()
    rows = conn.execute("SELECT DISTINCT label FROM items ORDER BY label").fetchall()
    conn.close()
    return ["All"] + [r["label"] for r in rows]

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/search.png", width=60)
st.sidebar.title("Campus Lost & Found")
page = st.sidebar.radio("Navigate", ["🏠 Home", "📋 Report Item", "🔎 Search Items"])
st.sidebar.markdown("---")
st.sidebar.markdown("#### Quick Tips")
st.sidebar.caption("Use clear, close-up images for better detections.")
st.sidebar.caption("Include specific location details for faster matches.")
st.sidebar.markdown("---")
st.sidebar.caption("Powered by YOLOv8 · Built with Streamlit")

apply_theme()

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("🔍 Campus Lost & Found")
    st.markdown(
        "Upload a photo of any lost or found item. "
        "YOLOv8 automatically detects and tags it, making it searchable for everyone on campus."
    )

    conn = get_db()
    total   = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    n_lost  = conn.execute("SELECT COUNT(*) FROM items WHERE type='lost'").fetchone()[0]
    n_found = conn.execute("SELECT COUNT(*) FROM items WHERE type='found'").fetchone()[0]
    conn.close()

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='stat-card'><b>Total Items</b><br><span style='font-size:1.8rem'>{total}</span></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='stat-card'><b>Lost Reports</b><br><span style='font-size:1.8rem'>{n_lost}</span></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='stat-card'><b>Found Reports</b><br><span style='font-size:1.8rem'>{n_found}</span></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Recent Activity")
    rows = search_items()[:6]
    if not rows:
        st.info("No items reported yet. Be the first to report one!")
    else:
        cols = st.columns(3)
        for i, row in enumerate(rows):
            with cols[i % 3]:
                chip_class = "status-lost" if row["type"] == "lost" else "status-found"
                chip_text = "LOST" if row["type"] == "lost" else "FOUND"
                st.markdown(
                    f"<span class='status-chip {chip_class}'>{chip_text}</span> <b>{row['label'].replace('_',' ').title()}</b>",
                    unsafe_allow_html=True,
                )
                if row["image_path"] and os.path.exists(row["image_path"]):
                    st.image(row["image_path"], use_container_width=True)
                st.caption(f"📍 {row['location'] or 'Location not specified'}  ·  {row['date_posted']}")
                st.markdown("---")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: REPORT ITEM
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📋 Report Item":
    st.title("📋 Report a Lost or Found Item")
    st.markdown("Upload a photo — we'll detect the item automatically.")

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Unable to load YOLO model: {exc}")
        st.stop()

    uploaded = st.file_uploader("Upload item photo", type=["jpg","jpeg","png","webp"])

    if uploaded:
        if uploaded.size > 8 * 1024 * 1024:
            st.error("Image is too large. Please upload a file under 8 MB.")
            st.stop()

        image = Image.open(uploaded).convert("RGB")
        image_np = np.array(image)

        conf_threshold = st.slider(
            "Detection confidence threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.35,
            step=0.05,
            help="Only detections above this confidence are shown.",
        )

        with st.spinner("Detecting objects…"):
            detections = [d for d in detect_objects(image_np, model) if d[1] >= conf_threshold]

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original photo", use_container_width=True)
        with col2:
            annotated = draw_boxes(image_np, detections)
            st.image(annotated, caption="Detected objects", use_container_width=True)

        if not detections:
            st.warning("No objects detected. Try a clearer photo.")
        else:
            st.success(f"Detected {len(detections)} object(s)!")

            label_options = list(dict.fromkeys([d[0] for d in detections]))
            selected_label = st.selectbox(
                "Select the item you are reporting:",
                label_options,
                format_func=lambda x: x.replace("_", " ").title()
            )
            selected_conf = next(c for l,c,_ in detections if l == selected_label)

            st.markdown("---")
            st.subheader("Fill in the details")

            item_type   = st.radio("Report type", ["Lost", "Found"], horizontal=True)
            description = st.text_area("Description (colour, brand, distinguishing features)", height=80)
            location    = st.text_input("Where was it lost / found?")
            contact     = st.text_input("Your contact (email or phone)")

            if st.button("📤 Submit Report", use_container_width=True):
                if not contact.strip() or not location.strip():
                    st.error("Please provide both contact and location details.")
                elif not is_valid_contact(contact):
                    st.error("Enter a valid email address or phone number.")
                else:
                    fname = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:10]}.jpg")
                    image.save(fname)
                    item_id = save_item(
                        item_type.lower(), selected_label,
                        description.strip(), location.strip(), contact.strip(), fname, selected_conf
                    )
                    st.success(f"✅ Report submitted! Your item ID is **{item_id}**")
                    st.balloons()

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: SEARCH
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔎 Search Items":
    st.title("🔎 Search Lost & Found Items")

    col1, col2, col3, col4 = st.columns([3,1,1,1])
    with col1:
        query = normalize_query(st.text_input("Search by keyword, object, or location", placeholder="e.g. bottle, library…"))
    with col2:
        item_type = st.selectbox("Type", ["All", "Lost", "Found"])
    with col3:
        label_filter = st.selectbox("Category", all_labels())
    with col4:
        min_conf = st.slider("Min conf", 0.0, 1.0, 0.0, 0.05)

    results = search_items(query, item_type, label_filter, min_conf)

    st.markdown(f"**{len(results)} result(s) found**")
    st.markdown("---")

    if not results:
        st.info("No items match your search. Try different keywords.")
    else:
        for row in results:
            with st.container():
                c1, c2 = st.columns([1, 3])
                with c1:
                    if row["image_path"] and os.path.exists(row["image_path"]):
                        st.image(row["image_path"], use_container_width=True)
                    else:
                        st.markdown("📷 No image")
                with c2:
                    badge = "🔴 **LOST**" if row["type"] == "lost" else "🟢 **FOUND**"
                    st.markdown(f"{badge} · `{row['label'].replace('_',' ').upper()}` · ID: `{row['id']}`")
                    if row["description"]:
                        st.markdown(row["description"])
                    st.caption(
                        f"📍 {row['location'] or '—'}  ·  "
                        f"📞 {row['contact']}  ·  "
                        f"🕐 {row['date_posted']}  ·  "
                        f"Confidence: {row['confidence']:.0%}"
                    )
                st.markdown("---")