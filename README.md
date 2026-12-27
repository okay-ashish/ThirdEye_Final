# ThirdEye — AI-Assisted Digital Forensic Investigation Platform

ThirdEye is a **Python / Flask + MySQL** web platform built for sequential digital forensic workflows: citizen/investigator complaint registration, composite facial sketch construction, sketch-to-face CycleGAN reconstruction, single-step biometric appearance variation synthesis, `1:N` facial recognition, and vector A4 forensic notice publishing with Administrator approval gating.

---

## Key Capabilities

1. **Role-Based Investigation Lifecycle (`user` vs. `admin`)**
   - Multi-step Crime Complaint Wizard (`templates/complaint_wizard.html`) with interactive Leaflet crime-scene geolocation, simplified **Step 3: Suspect Description (Optional)** fields, private disk storage (`instance/case_storage/<case_number>/`), and audio/document evidence attachments.
   - Full Admin case intake review (`submitted -> under_review -> approved / rejected / information_requested`), investigating officer assignment, immutable `complaint_timeline` audit trail, and Admin-gated public poster distribution.

2. **Global Responsive Shell & Light/Dark Themes**
   - Unified Light Mode and Dark Mode CSS theme system (`static/css/style.css`, `static/js/theme-manager.js`) across dashboards, complaint workflows, case workspace, sketch constructor, variations studio, and poster builder.
   - Persistent desktop expandable/collapsible sidebar (`260px` expanded ↔ `76px` icon-only rail via `thirdeye_sidebar_collapsed` in `localStorage`) synchronized with mobile drawer navigation.

3. **Branch A — Composite Sketch & CycleGAN Facial Reconstruction**
   - **Stage 1 (`Facial Composite Sketch Constructor`)**: Centered responsive Fabric.js workspace (`templates/sketch.html`, `static/js/sketch.js`) with compact icon-rail suspect panel, 8 modular feature categories (`head`, `hair`, `eyebrows`, `eyes`, `nose`, `lips`, `mustach`, `more`), Undo/Redo (`Ctrl+Z`/`Ctrl+Y`), Zoom (`70%–160%`), Center Guide, Snap Center, Layer Ordering, and PNG export.
   - **Stage 2 (`3D Sketch-to-Face Reconstruction`)**: Lazy-cached TorchScript CycleGAN (`face_reconstruction.py`, `model/sketch_to_face/cyclegan_model.pt`) with anatomical alignment and procedural fallback.

4. **Branch B — Authentic Reference Photograph & Biometric Matching**
   - Preserves citizen-uploaded photographs untouched (`source_kind='uploaded'`) and permits `1:N` biometric face matching (`dlib` / `face_recognition` 128-D descriptors in `utils.py`) strictly against enrolled profiles in the `persons` table (blocked on synthetic sketches/reconstructions).

5. **Stage 3 — Simplified Face Appearance Variations Studio (`templates/case_variations.html`, `face_variations.py`)**
   - Displays the **Original Reference Image** alongside streamlined supported appearance options (**Hair Appearance**, **Facial Hair**, **Eyewear / Spectacles**, **Age Appearance**, and **Headwear**).
   - Generates **strictly ONE illustrative composite variation per request** (no automatic generation on open), with **Generate Variation**, **Regenerate**, **Save and Use in Poster** (saving `ComplaintEvidence(evidence_type='variation')` + `.meta.json` while keeping the original image separate), and **Back to Case Workspace**.

6. **Stage 4 — Forensic Case Poster Studio (`templates/case_poster.html`, `poster_generator.py`)**
   - Pre-populated **Sections A–G Poster Details Form** (`Personal Details`, `Physical Appearance`, `Identification Marks`, `Clothing Details`, `Case Details`, `Investigating Authority Contact Details`, and `Poster Customization`) fed from saved case dossiers and simplified suspect attributes.
   - Supports 6 poster types (`Missing Person`, `Person of Interest`, `Identification Request`, `Public Information Notice`, `Wanted Notice`, `Custom Poster`), 5 templates, custom colors, optional Organization Logo upload, **Live A4 Preview**, **Print Poster**, **Edit Poster**, **Poster Generation History**, **A4 Vector PDF Download** (ReportLab), and **220-DPI PNG Download** (`PyMuPDF`).

---

## Technology Stack

- **Backend**: Python 3.11 (64-bit), Flask 3.x, Flask-SQLAlchemy, Flask-Bcrypt, Flask-WTF / CSRFProtect
- **Database**: MySQL 8.0+ (or MariaDB 10.4+) via `mysql-connector-python` / SQLAlchemy (`thirdeye_db`)
- **Frontend**: HTML5, CSS3, Bootstrap 5.3, Font Awesome 6, Fabric.js 5.3, Leaflet 1.9
- **AI / Computer Vision**: OpenCV, `dlib`, `face_recognition`, PyTorch (CPU), ONNX Runtime (`efficientnet_b0.onnx`), SciPy, Pillow
- **Publishing**: ReportLab (Vector A4 PDF), PyMuPDF (`pymupdf` 220-DPI PNG rasterizer)

---

## Database Schema Summary (`thirdeye_db`)

Defined in `models.py` and `thirdeye_db.example.sql`:
- **`users`**: Citizen (`user`) and Administrator (`admin`) accounts with bcrypt-hashed passwords.
- **`complaints`**: Crime complaints and approved forensic cases (`id` auto-increment PK, unique `TE-YYYY-XXXXXXXX` `complaint_number`, `created_by_id` FK → `users.id`, incident/suspect/officer fields, `status`, `created_at`, `updated_at`).
- **`complaint_evidence`**: Metadata & relative disk paths (`instance/case_storage/<complaint_number>/...`) for uploaded photos/audio/PDFs and generated sketches, reconstructions, variations, and posters (`source_evidence_id` lineage tracking, no BLOBs in MySQL).
- **`complaint_timeline`**: Immutable audit events for complaint creations, status transitions, artifact generation, and admin poster approvals.
- **`persons`**: Enrolled reference face encodings for Branch B biometric matching.

---

## Quick Windows Installation & Run Guide

### Prerequisites
- **Python 3.11 (64-bit)** (or Anaconda/Miniconda `python=3.11`)
- **MySQL 8.0 Server** running locally on `localhost:3306`

### Step 1 — Automated Setup
Double-click **`SETUP.bat`** (or run from PowerShell / Command Prompt in the project root):
```bat
SETUP.bat
```
`SETUP.bat` verifies Python, creates `.venv`, installs CPU PyTorch + `requirements.txt`, initializes `.env` from `.env.example`, verifies/creates the MySQL database schema (`scripts\migrate_db.py`), and validates model/asset files.

*(If your local MySQL `root` account has a password, set `THIRDEYE_DB_PASSWORD` inside `.env` before running `RUN_PROJECT.bat`.)*

### Step 2 — Optional Sample Users
Create an admin or sample citizen account if starting from an empty database:
```bat
.venv\Scripts\python.exe create_admin.py
.venv\Scripts\python.exe create_user.py
```

### Step 3 — Launch ThirdEye
Double-click **`RUN_PROJECT.bat`**:
```bat
RUN_PROJECT.bat
```
Wait for startup checks to complete; ThirdEye opens automatically at **`http://127.0.0.1:5000/`**.

---

## Running Automated Regression Tests

```bat
RUN_TESTS.bat
```
*(Or in PowerShell without interactive pause: `$env:THIRDEYE_NO_PAUSE='1'; .\RUN_TESTS.bat`.)*

All automated test suites (`test_phase2_complaint_models.py` through `test_phase7_corrections_e2e.py` and `scripts/run_isolated_tests.py`) execute against **isolated in-memory SQLite (`sqlite:///:memory:`) and temporary directories**, ensuring zero writes to live MySQL databases.

Browser E2E suite (Playwright Chromium against an isolated temporary test DB):
```bat
python scripts\run_e2e_browser_qa.py
```

---

## Repository Assets Note (`>100 MB` Excluded Weights)

To stay within GitHub's 100 MB file-size limit, oversized optional model weights are excluded via `.gitignore`:
- `model/face_reaging/face_reaging.onnx` (118.48 MB)
- `model/face_inpainting/lama_fp32.onnx` (198.41 MB)

Core models (`model/sketch_to_face/cyclegan_model.pt` and `model/face_parsing/efficientnet_b0.onnx`) are included, and `face_variations.py` includes landmark-guided procedural/age synthesis fallback when `face_reaging.onnx` is not present locally.

---

## Troubleshooting

- **`dlib` wheel fails on Windows during `pip install`**: Install Visual Studio Build Tools (*Desktop development with C++*), or use Conda:
  ```bat
  conda create -n ThirdEye311 python=3.11 -y
  conda activate ThirdEye311
  conda install -c conda-forge dlib -y
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  ```
- **MySQL Access Denied / Connection Refused**: Ensure the `MySQL80` Windows service is running (`services.msc`) and verify `THIRDEYE_DB_HOST`, `THIRDEYE_DB_PORT`, `THIRDEYE_DB_USER`, `THIRDEYE_DB_PASSWORD`, and `THIRDEYE_DB_NAME` in `.env`.
- **Port 5000 already in use**: Set `THIRDEYE_PORT=5050` in `.env` and re-run `RUN_PROJECT.bat`.
