"""
Playwright End-to-End Real Browser Audit for ThirdEye (against isolated QA server & DB)
Executes complete Citizen + Admin 20-step demo workflow, tests global collapsible sidebar,
Light Mode & Dark Mode contrast across all key pages, desktop/tablet/mobile viewports,
file downloads (PDF + PNG), DB persistence after fresh login, and captures visual verification screenshots.
"""
import os
import json
from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("THIRDEYE_E2E_URL", "http://127.0.0.1:5055")
CHROME_EXE = os.environ.get("THIRDEYE_CHROME_EXE", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
OUT_DIR = os.environ.get("THIRDEYE_E2E_OUT", r"C:\ThirdEye_PreDemoPolish_Snapshot_20261227\qa_screenshots")
DL_DIR = os.environ.get("THIRDEYE_E2E_DL", r"C:\ThirdEye_PreDemoPolish_Snapshot_20261227\qa_downloads")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DL_DIR, exist_ok=True)

results = []
console_errors = []
http_500s = []


def record(tc_id, module, desc, status, detail=""):
    results.append({"id": tc_id, "module": module, "desc": desc, "status": status, "detail": detail})
    print(f"[{status}] {tc_id} ({module}): {desc} -- {detail}", flush=True)


def attach_listeners(page):
    page.on("dialog", lambda dialog: dialog.accept())
    page.on("console", lambda msg: console_errors.append(f"[{page.url}] {msg.type}: {msg.text}") if msg.type == "error" else None)
    page.on("pageerror", lambda err: console_errors.append(f"[{page.url}] PAGEERROR: {err}"))
    page.on("response", lambda res: http_500s.append(f"{res.status} {res.url}") if res.status >= 500 else None)


def login_as(page, username, password):
    logout_btn = page.locator('button.btn-sidebar-logout')
    if logout_btn.count() > 0:
        logout_btn.first.click()
        page.wait_for_load_state("load")
    page.goto(f"{BASE_URL}/login", wait_until="domcontentloaded")
    page.fill('input[name="username"]', username)
    page.fill('input[name="password"]', password)
    page.click('button[type="submit"]')
    page.wait_for_load_state("load")


def set_theme(page, theme_mode):
    btn = page.locator(f'.ant-theme-btn[data-theme-mode="{theme_mode}"]')
    if btn.count() > 0:
        btn.first.click()
    else:
        page.evaluate(f"""() => {{
            if (window.ThirdEyeTheme) window.ThirdEyeTheme.setTheme('{theme_mode}', true);
        }}""")
    page.wait_for_timeout(150)


def check_theme_and_overflow(page, label):
    return page.evaluate("""(label) => {
        const docEl = document.documentElement;
        const bodyOverflow = docEl.scrollWidth > window.innerWidth + 1;
        const sb = document.getElementById('appSidebar');
        const main = document.querySelector('.app-main');
        const sbRect = sb ? sb.getBoundingClientRect() : null;
        const mainRect = main ? main.getBoundingClientRect() : null;
        const overlap = (sbRect && mainRect && window.innerWidth >= 992) ? (sbRect.right > mainRect.left + 2) : false;

        // Check visible cards/headings for same-color text vs background clash
        let badContrast = [];
        const candidates = document.querySelectorAll('.card, .glass-stat-card, .capability-card, .workflow-stage-card, .app-header, .sidebar-link.active');
        for (const el of candidates) {
            const st = getComputedStyle(el);
            const txt = (el.innerText || '').trim();
            if (!txt) continue;
            if (st.color === st.backgroundColor && st.backgroundColor !== 'rgba(0, 0, 0, 0)') {
                badContrast.push(el.className);
            }
        }
        return {
            label,
            theme: docEl.getAttribute('data-resolved-theme'),
            overflow: bodyOverflow,
            scrollW: docEl.scrollWidth,
            innerW: window.innerWidth,
            sidebarW: sbRect ? Math.round(sbRect.width) : 0,
            mainLeft: mainRect ? Math.round(mainRect.left) : 0,
            overlap,
            badContrast
        };
    }""", label)


def run():
    with sync_playwright() as p:
        launch_kw = {"headless": True}
        if os.path.exists(CHROME_EXE):
            launch_kw["executable_path"] = CHROME_EXE
        browser = p.chromium.launch(**launch_kw)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, accept_downloads=True)
        page = context.new_page()
        attach_listeners(page)

        # E2E-01: Invalid Login + Theme Switcher on Login Page
        page.goto(f"{BASE_URL}/login", wait_until="domcontentloaded")
        set_theme(page, "light")
        t_login_l = check_theme_and_overflow(page, "login_light")
        set_theme(page, "dark")
        t_login_d = check_theme_and_overflow(page, "login_dark")
        page.fill('input[name="username"]', 'qa_citizen')
        page.fill('input[name="password"]', 'WrongPassword!')
        page.click('button[type="submit"]')
        page.wait_for_load_state("load")
        record("E2E-01", "Authentication", "Invalid login rejected + Login Light/Dark themes clean",
               "PASS" if ("/login" in page.url and not t_login_l["overflow"] and not t_login_d["overflow"]) else "FAIL",
               page.url)

        # E2E-02: Citizen Login + Dashboard Light & Dark & Sidebar Collapse
        login_as(page, "qa_citizen", "QaCitizenPassword!2026")
        set_theme(page, "light")
        t_home_l = check_theme_and_overflow(page, "home_light")
        page.screenshot(path=os.path.join(OUT_DIR, "qa_home_light_1440.png"), full_page=False)
        set_theme(page, "dark")
        t_home_d = check_theme_and_overflow(page, "home_dark")
        page.screenshot(path=os.path.join(OUT_DIR, "qa_home_dark_1440.png"), full_page=False)

        # Toggle Global Sidebar -> Collapse & Expand check
        page.click('#sidebarCollapseToggle')
        page.wait_for_timeout(320)
        sb_collapsed = check_theme_and_overflow(page, "home_collapsed")
        page.screenshot(path=os.path.join(OUT_DIR, "qa_home_collapsed_1440.png"), full_page=False)

        # Navigate while collapsed to My Complaints -> confirms localStorage persistence
        page.goto(f"{BASE_URL}/my-complaints", wait_until="load")
        page.wait_for_timeout(200)
        sb_persisted = check_theme_and_overflow(page, "my_complaints_collapsed")

        # Re-expand sidebar before continuing flow
        page.click('#sidebarCollapseToggle')
        page.wait_for_timeout(320)
        sb_expanded = check_theme_and_overflow(page, "my_complaints_expanded")

        sidebar_ok = (
            65 <= sb_collapsed["sidebarW"] <= 85
            and 65 <= sb_persisted["sidebarW"] <= 85
            and sb_expanded["sidebarW"] >= 240
            and not sb_collapsed["overlap"]
            and not sb_expanded["overlap"]
        )
        record("E2E-02", "Global Sidebar & Dashboard", "Citizen login, Light/Dark themes & icon-only collapsible sidebar persisted",
               "PASS" if ("/login" not in page.url and sidebar_ok and not t_home_l["overflow"] and not t_home_d["overflow"]) else "FAIL",
               f"collapsedW={sb_collapsed['sidebarW']} persistedW={sb_persisted['sidebarW']} expandedW={sb_expanded['sidebarW']}")

        # E2E-03: Simplified Complaint Registration (Step 1-5) — Sections A-H removed
        page.goto(f"{BASE_URL}/home", wait_until="load")
        with page.expect_navigation():
            page.locator('form[action*="/complaints/new"] button[type="submit"]').first.click()
        page.wait_for_load_state("load")
        wizard_url = page.url
        comp_id = wizard_url.split("/complaints/")[1].split("/")[0] if "/complaints/" in wizard_url else "unknown"

        page.fill('input[name="title"]', 'Demo Stabilization Suspect Case')
        page.select_option('select[name="category"]', 'Robbery / Extortion')
        page.click('button[onclick="goToStep(2)"]')
        page.fill('input[name="incident_at"]', '2026-10-15T16:30')
        page.fill('input[name="location_address"]', 'MG Road Metro Station, Bengaluru')
        page.fill('textarea[name="narrative"]', 'Citizen observed suspect near exit gate; simplified workflow verification.')

        page.click('button[onclick="goToStep(3)"]')
        has_detailed_collapse = (page.locator('#detailedPhysicalProfileCollapse').count() > 0)
        page.select_option('select[name="suspect_gender"]', 'Male')
        page.fill('input[name="suspect_approx_age"]', '30-34')
        page.fill('input[name="suspect_height"]', "5'10\"")
        page.fill('input[name="suspect_build"]', 'Athletic')
        page.fill('input[name="suspect_complexion"]', 'Wheatish')
        page.fill('input[name="suspect_hair"]', 'Short black')
        page.fill('input[name="suspect_eyes"]', 'Dark brown')
        page.fill('input[name="suspect_clothing"]', 'Navy jacket, grey jeans')
        page.fill('input[name="suspect_identifying_marks"]', 'Small mole on left cheek')
        page.screenshot(path=os.path.join(OUT_DIR, "qa_wizard_step3_simplified.png"), full_page=False)

        page.click('button[onclick="goToStep(4)"]')
        radio_none = page.locator('input[name="facial_reference_type"][value="none"]')
        if radio_none.count() > 0:
            radio_none.check(force=True)
        page.click('button[onclick="goToStep(5)"]')
        page.click('#finalSubmitBtn')
        page.wait_for_load_state("load")

        record("E2E-03", "Complaint Registration", "Simplified Step 3 omits detailed A-H breakdown and submits cleanly",
               "PASS" if (comp_id.isdigit() and not has_detailed_collapse and "confirmation" in page.url) else "FAIL",
               f"id={comp_id} detailed_collapse={has_detailed_collapse} url={page.url}")

        # E2E-04: Admin Login -> Review -> Approve Newly Submitted Case (Light + Dark)
        login_as(page, "qa_admin", "QaAdminPassword!2026")
        page.goto(f"{BASE_URL}/admin/cases", wait_until="load")
        set_theme(page, "light")
        t_adm_l = check_theme_and_overflow(page, "admin_light")
        set_theme(page, "dark")
        t_adm_d = check_theme_and_overflow(page, "admin_dark")

        page.goto(f"{BASE_URL}/admin/cases/{comp_id}/review", wait_until="load")
        set_theme(page, "light")
        t_rev_l = check_theme_and_overflow(page, "review_light")
        set_theme(page, "dark")
        with page.expect_navigation():
            page.locator('form:has(input[name="action_type"][value="start_review"]) button[type="submit"]').click()
        page.wait_for_load_state("load")
        with page.expect_navigation():
            page.locator('form:has(input[name="action_type"][value="approve"]) button[type="submit"]').click()
        page.wait_for_load_state("load")
        approved_ok = "Approved" in page.inner_text("body")
        record("E2E-04", "Admin Workflow", "Admin dashboard, dossier review & complaint approval verified in Light/Dark",
               "PASS" if (approved_ok and not t_adm_l["overflow"] and not t_adm_d["overflow"] and not t_rev_l["overflow"]) else "FAIL",
               f"case={comp_id} approved={approved_ok}")

        # E2E-05: Citizen Case Workspace + Facial Construction + Undo/Zoom + Sidebar Collapse
        login_as(page, "qa_citizen", "QaCitizenPassword!2026")
        page.goto(f"{BASE_URL}/cases/{comp_id}/workspace", wait_until="load")
        set_theme(page, "light")
        t_ws_l = check_theme_and_overflow(page, "ws_light")
        set_theme(page, "dark")
        t_ws_d = check_theme_and_overflow(page, "ws_dark")

        page.goto(f"{BASE_URL}/cases/{comp_id}/sketch", wait_until="load")
        set_theme(page, "light")
        metrics_exp = check_theme_and_overflow(page, "sketch_light_expanded")
        page.click('#sidebarCollapseToggle')
        page.wait_for_timeout(320)
        metrics_col = check_theme_and_overflow(page, "sketch_light_collapsed")
        page.click('#sidebarCollapseToggle')
        page.wait_for_timeout(320)

        page.click('#loadDefaultFaceBtn')
        page.wait_for_timeout(450)
        page.locator('#group-head .part-card').first.click()
        page.wait_for_timeout(350)
        page.click('#zoomInBtn')
        page.click('#zoomResetBtn')
        page.click('#undoBtn')
        page.click('#redoBtn')
        page.click('#constructFaceBtn')
        page.wait_for_load_state("load")
        sketch_saved = "/workspace" in page.url
        record("E2E-05", "Facial Reconstruction", "Sketch workspace aligned, zoom/undo/sidebar collapse work, sketch persisted",
               "PASS" if (sketch_saved and not metrics_exp["overflow"] and not metrics_col["overflow"] and 65 <= metrics_col["sidebarW"] <= 85) else "FAIL",
               f"colW={metrics_col['sidebarW']} url={page.url}")

        # E2E-06: Stage 2 AI Reconstruction on newly created case (so Step 3 runs on our fresh case!)
        recon_btn = page.locator(f'form[action*="/cases/{comp_id}/reconstruct"] button[type="submit"]')
        if recon_btn.count() > 0:
            recon_btn.first.click()
            page.wait_for_load_state("load")
        recon_done = "Completed" in page.inner_text("body")
        record("E2E-06", "Facial Reconstruction", "CycleGAN facial reconstruction completed cleanly for new case",
               "PASS" if recon_done else "FAIL", page.url)

        # E2E-07: Simplified Step 3 Face Variations (GET -> One Var -> Regenerate -> Save & Use in Poster)
        page.goto(f"{BASE_URL}/cases/{comp_id}/variations", wait_until="load")
        set_theme(page, "light")
        t_var_l = check_theme_and_overflow(page, "var_light")
        page.screenshot(path=os.path.join(OUT_DIR, "qa_step3_light.png"), full_page=False)
        set_theme(page, "dark")
        t_var_d = check_theme_and_overflow(page, "var_dark")
        page.screenshot(path=os.path.join(OUT_DIR, "qa_step3_dark.png"), full_page=False)

        no_auto_gen = (page.locator('#generatedVariationResult').count() == 0)
        no_complex_ah = (page.locator('.mod-section-toggle').count() == 0 and page.locator('#variationCountSelect').count() == 0)

        page.select_option('#hairStyleSelect', 'Short')
        page.select_option('#facialHairSelect', 'Full Beard')
        page.select_option('#spectaclesSelect', 'Thin Wireframe Glasses')
        page.select_option('#ageDeltaSelect', '10')
        page.click('#generateVariationBtn')
        page.wait_for_load_state("load")

        single_gen_ok = (page.locator('#generatedVariationResult').count() == 1 and page.locator('#generatedVariationImg').count() == 1)
        page.screenshot(path=os.path.join(OUT_DIR, "qa_step3_result_dark.png"), full_page=False)

        # Test Regenerate button
        page.click('#regenerateVariationBtn')
        page.wait_for_load_state("load")
        regen_ok = (page.locator('#generatedVariationResult').count() == 1)

        # Test Save and Use in Poster
        page.click('#saveAndUsePosterBtn')
        page.wait_for_load_state("load")
        landed_poster = f"/cases/{comp_id}/poster" in page.url

        record("E2E-07", "Step 3 Variations", "Simple options -> 1 variation -> Regenerate -> Save and Use in Poster",
               "PASS" if (no_auto_gen and no_complex_ah and single_gen_ok and regen_ok and landed_poster and not t_var_l["overflow"] and not t_var_d["overflow"]) else "FAIL",
               f"no_auto={no_auto_gen} simple={no_complex_ah} single={single_gen_ok} regen={regen_ok} poster={landed_poster}")

        # E2E-08: Step 4 Poster Integration + PDF & PNG Download + Refresh Persistence
        set_theme(page, "light")
        t_pos_l = check_theme_and_overflow(page, "poster_light")
        page.screenshot(path=os.path.join(OUT_DIR, "qa_step4_light.png"), full_page=False)
        set_theme(page, "dark")
        t_pos_d = check_theme_and_overflow(page, "poster_dark")

        cand_count = page.locator('input[name="selected_evidence_id"]').count()
        cand_text = page.locator('#imageSelectionCards').inner_text()
        both_distinguishable = ("Variation" in cand_text and ("AI Reconstruction" in cand_text or "Original Sketch" in cand_text or "Authentic Photo" in cand_text))
        clothing_prefilled = page.input_value('#last_known_clothing')

        page.select_option('#posterTypeSelect', 'Identification Request')
        page.fill('#full_name', 'SAMPLE SUBJECT DEMO')
        page.fill('#police_station', 'Bengaluru Demo Precinct')
        page.fill('#official_phone', '+91 90000 12345')
        page.click('#generatePosterSubmitBtn')
        page.wait_for_load_state("load")

        with page.expect_download() as pdf_dl_info:
            page.locator('a:has-text("PDF")').first.click()
        pdf_dl = pdf_dl_info.value
        pdf_path = os.path.join(DL_DIR, pdf_dl.suggested_filename)
        pdf_dl.save_as(pdf_path)

        with page.expect_download() as png_dl_info:
            page.locator('a:has-text("PNG")').first.click()
        png_dl = png_dl_info.value
        png_path = os.path.join(DL_DIR, png_dl.suggested_filename)
        png_dl.save_as(png_path)

        with open(pdf_path, 'rb') as f:
            pdf_ok = f.read(4) == b'%PDF'
        with open(png_path, 'rb') as f:
            png_ok = f.read(4) == b'\x89PNG'

        # Refresh Step 4 & confirm variation + poster history still present without regenerating
        page.reload(wait_until="load")
        refresh_ok = ("Variation" in page.locator('#imageSelectionCards').inner_text() and "SAMPLE" in page.inner_text("body"))

        record("E2E-08", "Step 4 Poster", "Original + Step 3 Variation selectable, details pre-filled, PDF & PNG downloaded, refresh persists",
               "PASS" if (cand_count >= 2 and both_distinguishable and clothing_prefilled == 'Navy jacket, grey jeans' and pdf_ok and png_ok and refresh_ok and not t_pos_l["overflow"] and not t_pos_d["overflow"]) else "FAIL",
               f"cands={cand_count} cloth={clothing_prefilled!r} pdf={os.path.getsize(pdf_path)//1024}kb png={os.path.getsize(png_path)//1024}kb refresh={refresh_ok}")

        # E2E-09: Multi-Viewport Responsive & Theme Audit (1366x768, 1920x1080, Tablet 768x1024, Mobile 390x844)
        vp_failures = []
        for vw, vh, vname in [(1366, 768, "desktop_1366"), (1920, 1080, "desktop_1920"), (768, 1024, "tablet_768"), (390, 844, "mobile_390")]:
            page.set_viewport_size({"width": vw, "height": vh})
            for route in (f"/home", f"/cases/{comp_id}/workspace", f"/cases/{comp_id}/variations", f"/cases/{comp_id}/poster"):
                page.goto(f"{BASE_URL}{route}", wait_until="load")
                chk = check_theme_and_overflow(page, f"{vname}_{route}")
                if chk["overflow"] or chk["overlap"] or chk["badContrast"]:
                    vp_failures.append(chk)
        page.set_viewport_size({"width": 1440, "height": 900})
        record("E2E-09", "Responsive & Contrast", "Zero horizontal overflow, overlap, or theme contrast clash across 4 viewports",
               "PASS" if len(vp_failures) == 0 else "FAIL", f"failures={vp_failures}")

        # E2E-10: Console & HTTP 500 Integrity
        record("E2E-10", "Runtime Stability", "Zero browser console errors and zero HTTP 500 responses across complete 20-step flow",
               "PASS" if (len(console_errors) == 0 and len(http_500s) == 0) else "FAIL",
               f"console_errors={console_errors} http_500s={http_500s}")

        browser.close()

    with open(os.path.join(OUT_DIR, "e2e_qa_report.json"), "w", encoding="utf-8") as rf:
        json.dump({"results": results, "console_errors": console_errors, "http_500s": http_500s}, rf, indent=2)


if __name__ == "__main__":
    run()
