# Changelog — ThirdEye Forensic Investigation Platform

All notable bug fixes, layout improvements, feature implementations, security updates, cleanups, and Windows packaging enhancements completed during final verification.

---

## [1.2.0] - 2026-12-27

### Changed & Simplified (Pre-Demo Stabilization)
- **Stage 3 Single-Variation Simplification (`templates/case_variations.html`, `app.py`, `templates/case_workspace.html`)**
  - Streamlined Step 3 (`Face Appearance Variations Studio`) to display the original facial reference alongside simple supported appearance controls (`hair_style`, `facial_hair`, `spectacles`, `age_delta`, `headwear`) with **strictly one generated variation per request** (`count=1`), **Regenerate**, **Save and Use in Poster**, and **Back to Case Workspace**.
- **Simplified Suspect Description (`templates/complaint_wizard.html`, `app.py`)**
  - Removed the lengthy Sections A–H collapsible physical-profile panel from the citizen complaint wizard UI while keeping backward-compatible database storage (`suspect_physical_profile`) and Stage 4 poster field pre-population (`_build_poster_defaults`).
- **Global Expandable/Collapsible Sidebar (`templates/layout.html`, `static/css/style.css`, `templates/sketch.html`, `static/js/sketch.js`)**
  - Added desktop `260px` ↔ `76px` icon-only rail toggle with `localStorage` persistence (`thirdeye_sidebar_collapsed`), Sketch workspace desktop toggle/rail synchronization (`#toggleSidebarDesktopBtn`, `#sidebarSuspectRailIcon`), and preserved responsive mobile drawer behavior.
- **Light Mode / Dark Mode Consistency & Chromium Form Submit Fix (`static/css/style.css`, templates)**
  - Fixed `--bg-card`, `--bs-secondary-rgb`, `.badge.bg-secondary`, `.alert-info`/`.alert-warning`, native `<select> option` Dark/Light styling, semantic badge colors, and deferred button-disable handlers (`setTimeout(..., 0)`) on native POST forms across `case_variations.html`, `case_poster.html`, `reconstructed_face.html`, and `photo_to_sketch.html`.
- **Verification Suites (`test_phase7_corrections_e2e.py`, `scripts/run_e2e_browser_qa.py`)**
  - Updated Phase 7 tests and added 10-scenario headless Chromium E2E QA script covering auth, simplified wizard, admin review, sketch constructor, CycleGAN reconstruction, single-variation flow, Stage 4 poster PDF/PNG download, Dark/Light contrast, and responsive viewports.

---

## [1.1.0] - 2026-12-27

### Added
- **Correction 1 — Selective Appearance Variations Studio (`templates/case_variations.html`, `app.py`, `face_variations.py`)**
  - Replaced direct auto-generation on `GET /cases/<id>/variations` with an interactive pre-populated physical description studio reusing `_physical_description_fields.html` (**Sections A–H** from Complaint Step 1 / Step 3).
  - Added **Keep Original Features**, **Select Features to Modify** (per-section modification toggles `mod_section_A` through `mod_section_H`), **Reset to Original Description**, **Number of Variations** (`1–6`), **Generate Variations**, **Regenerate Variations**, **Compare Variations** (side-by-side reference view), **Select Variation**, **Save Variation** (deduplicated permanent case evidence storage with `.meta.json` metadata), **Download PNG** (`/cases/<id>/variations/download/...` and `/cases/<id>/variations/evidence/<id>/download`), **Saved Variation History**, **Back**, and **Cancel** controls.
  - Extended `face_variations.py` with anatomically anchored synthesis across Sections A–H: unified Delaunay piecewise-affine landmark structure morphing (face shape, forehead, jawline, chin, cheekbones, eye spacing/size/shape, brow shape, nose length/width/shape, lip thickness/width/shape, ear size/shape), LAB skin-tone & complexion synthesis, iris/brow pigment & eyelash density, hair color tinting (`_tint_hair_bgr`) / hairline / partial baldness, extended goatee/sideburn/moustache variants, dermal scars/moles/birthmarks/tattoos, and `modified_sections` strict isolation of unaltered attributes.
- **Correction 2 — Stage 4 Forensic Case Poster Studio (`templates/case_poster.html`, `poster_generator.py`, `app.py`)**
  - Built a dedicated **Sections A–G Poster Details Form** (`Personal Details`, `Physical Appearance`, `Identification Marks`, `Clothing Details`, `Case Details`, `Contact Details`, `Poster Customization`) auto-populated from saved case dossiers before poster rendering.
  - Added Poster Type presets (`Missing Person`, `Person of Interest`, `Identification Request`, `Public Information Notice`, `Wanted Notice`, `Custom Poster`), Template selection (`1–5`), Background/Text color pickers, optional Organization Logo upload, Issue Date, Additional Public Message, Computer-Generated Composite Disclaimer, Live A4 Preview, **Print Poster**, **Edit Poster** (`?edit_poster_id=`), **Reset Form**, and **Generated Poster History**.
  - Added `render_comprehensive_poster` (with `simpleSplit` line-wrapping and dynamic height sizing to eliminate overlapping or clipped descriptions) and `render_poster_pdf_to_png` (`PyMuPDF` 220-DPI PNG companion output) plus `/cases/<id>/poster/<evidence_id>/download-png` with Admin approval & ownership RBAC.
- **Schema & Migrations (`models.py`, `services/complaint_service.py`, `scripts/migrate_db.py`, `thirdeye_db.example.sql`)**
  - Added nullable `complaints.suspect_physical_profile` JSON column + `extract_physical_profile()` helper and non-destructive migration script `scripts/migrate_db.py`.
- **Automated Regression & Browser E2E Coverage (`test_phase7_corrections_e2e.py`, `scripts/run_e2e_browser_qa.py`)**
  - Added comprehensive isolated SQLite regression suite (`test_phase7_corrections_e2e.py`) and end-to-end Playwright headless Chrome verification script (`scripts/run_e2e_browser_qa.py`).
- **Windows Runnable Packaging (`SETUP.bat`, `RUN_PROJECT.bat`, `RUN_TESTS.bat`, updated `run.bat`)**
  - Added directory-independent Windows setup, health-checked browser auto-launch, and automated isolated test runners without hardcoded machine paths.

### Fixed
- **Correction 3 — Facial Composite Sketch Workspace Alignment (`templates/sketch.html`, `static/css/style.css`, `static/js/sketch.js`)**
  - Removed duplicate `margin-left: 295px` offset shifting `.app-main` rightward by 295px.
  - Unified `--sidebar-width` (`280px` at 992–1439px, `295px` at `>=1440px`), centered `.sketch-center-shell`, added collapsible desktop sidebar toggle (`.app-wrapper.sidebar-collapsed`), implemented responsive Fabric.js canvas viewport scaling (`fitCanvasViewport()`), Undo/Redo history stack (`Ctrl+Z`/`Ctrl+Y`), and Zoom (`70%–160%`).
  - Removed redundant inner canvas border and fixed Light Mode white-on-white sidebar/stage-card contrast defects (`static/css/style.css`).
- **Route Ordering & API Fixes (`app.py`)**
  - Fixed stacked route decorator order on `admin_dashboard`, `create_variations`, and `my_complaints` so `url_for('my_complaints')` resolves canonically to `/my-complaints`.
  - Updated `api_get_suspect_description` to prioritize explicit structured `suspect_physical_profile` facial-hair data while preserving legacy free-text `suspect_hair` extraction.
  - Updated Stage 3 and Stage 4 workflow cards in `templates/case_workspace.html` from blind POST submissions to GET studio links (`case_variations` and `case_poster`).
  - Fixed `warp_triangle` in `face_variations.py` to support both 3-channel BGR and 4-channel BGRA images without shape broadcast errors and calibrated wireframe eyewear rim radius (`0.165 * fw`) to eliminate central bridge overlap.
  - Updated `draw_fitted_image` caption sizing in `poster_generator.py` and `#livePosterPreviewPaper` word-wrapping in `templates/case_poster.html` so long portrait banners never clip mid-word.

### Changed & Cleaned
- Updated `requirements.txt` (added `PyMuPDF>=1.24.0` and `pytest>=8.0.0`), `.env.example`, `.gitignore`, `README.md`, and `app.py` `__main__` entrypoint (`THIRDEYE_HOST` / `THIRDEYE_PORT` / `FLASK_DEBUG`).
- Executed verified safe cleanup of unused benchmark dumps (`static/benchmark_eval`), obsolete variation/screenshot test sets (`static/test_variations`, `static/screenshots`), temporary session caches, LaTeX intermediate compiler files, orphaned test `case_storage` folders, and Python caches — reclaiming **389.66 MB** (`1,059` files removed) while keeping all AI models, live database cases, core source code, assets, documentation, and test suites intact.
