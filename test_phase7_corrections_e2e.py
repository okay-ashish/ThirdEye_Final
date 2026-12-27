"""
test_phase7_corrections_e2e.py — Final Stabilization & Workflow Verification
=========================================================================
Isolated SQLite + temp storage regression suite validating:
  1. Simplified Step 3 (Face Variations):
     - GET /variations renders pre-loaded original reference + simple options
       (hair, facial hair, eyewear, age, headwear) without auto-generating.
     - Sections A-H multi-card form, variation count dropdown, and gallery are removed.
     - POST generates strictly ONE variation per request (Generate & Regenerate).
     - Save and Use in Poster persists artifact against the case (deduplicated),
       preserves original facial image separately, and redirects to Step 4.
  2. Simplified Suspect Description Workflow:
     - Complaint Wizard Step 3 omits detailed Sections A-H breakdown while retaining
       concise suspect description fields and backend compatibility.
  3. Global Collapsible Sidebar & Sketch Workspace:
     - Shared global sidebar toggle present across dashboards, wizard, workspace,
       sketch, variations, and poster pages; sketch workspace centered shell preserved.
  4. Stage 4 Poster Studio Integration:
     - Original image + generated Step 3 variation both selectable and distinguishable.
     - A4 PDF + high-res PNG generation, wrapping, Edit reload, and Admin approval gating.
"""

import os
import sys

if sys.platform == 'win32':
    candidate_dll_dirs = [
        os.path.join(sys.prefix, "Library", "bin"),
        os.path.join(sys.prefix, "DLLs"),
        os.path.join(sys.base_prefix, "Library", "bin"),
        os.path.join(sys.base_prefix, "DLLs"),
    ]
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidate_dll_dirs.insert(0, os.path.join(conda_prefix, "Library", "bin"))
    for d in candidate_dll_dirs:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except (AttributeError, OSError):
                pass

import io
import shutil
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from werkzeug.datastructures import FileStorage

os.environ["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
os.environ["TESTING"] = "True"

from app import app, db
from models import User, ComplaintEvidence
from services.complaint_service import create_draft_complaint, update_draft_complaint, submit_complaint, attach_evidence_file
from services.workflow_service import transition_case_status, save_case_artifact, approve_poster_for_distribution
import face_variations as fv


def _sample_face_png_bytes():
    """Loads a real frontal face from static/person_db if available, otherwise draws synthetic face."""
    sample_path = os.path.join(os.path.dirname(__file__), 'static', 'person_db', 'test_person.jpg')
    if os.path.isfile(sample_path):
        img = cv2.imread(sample_path)
        if img is not None:
            _, buf = cv2.imencode('.png', img)
            return buf.tobytes()
    img = np.full((320, 320, 3), 210, dtype=np.uint8)
    cv2.ellipse(img, (160, 160), (75, 100), 0, 0, 360, (190, 165, 145), -1)
    cv2.circle(img, (130, 140), 8, (40, 40, 40), -1)
    cv2.circle(img, (190, 140), 8, (40, 40, 40), -1)
    cv2.ellipse(img, (160, 200), (22, 8), 0, 0, 180, (70, 50, 50), 2)
    _, buf = cv2.imencode('.png', img)
    return buf.tobytes()


class Phase7CorrectionsTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        cls.test_storage_root = tempfile.mkdtemp(prefix="thirdeye_p7_storage_")
        cls.p1 = patch('services.complaint_service.get_case_storage_root', return_value=cls.test_storage_root)
        cls.p2 = patch('services.workflow_service.get_case_storage_root', return_value=cls.test_storage_root)
        cls.p3 = patch('app.get_case_storage_root', return_value=cls.test_storage_root)
        cls.p1.start()
        cls.p2.start()
        cls.p3.start()

    @classmethod
    def tearDownClass(cls):
        cls.p3.stop()
        cls.p2.stop()
        cls.p1.stop()
        shutil.rmtree(cls.test_storage_root, ignore_errors=True)

    def setUp(self):
        self.ctx = app.app_context()
        self.ctx.push()
        db.create_all()
        self.client = app.test_client()

        self.citizen = User(username='p7_citizen', password='Password!2026', role='user', full_name='QA Citizen')
        self.other = User(username='p7_other', password='Password!2026', role='user', full_name='Other User')
        self.admin = User(username='p7_admin', password='AdminPassword!2026', role='admin', full_name='Inspector QA')
        db.session.add_all([self.citizen, self.other, self.admin])
        db.session.commit()

        # Approved Branch B case with simplified suspect description
        c = create_draft_complaint(self.citizen.id)
        update_draft_complaint(c.id, self.citizen.id, {
            'title': 'Sample Missing Person Inquiry',
            'category': 'Missing Person',
            'incident_at': '2026-10-12T14:30',
            'location_address': 'MG Road Metro Station, Bengaluru',
            'narrative': 'Sample investigation case with concise suspect description.',
            'facial_reference_type': 'photo_normal',
            'suspect_gender': 'Male',
            'suspect_approx_age': '32',
            'suspect_height': '5 ft 10 in',
            'suspect_build': 'Medium Athletic',
            'suspect_complexion': 'Clear / Smooth',
            'suspect_hair': 'Short Dark Brown',
            'suspect_eyes': 'Dark Brown',
            'suspect_clothing': 'Navy hooded sweatshirt',
            'suspect_identifying_marks': 'Small mole below left eye',
        })
        fs = FileStorage(stream=io.BytesIO(_sample_face_png_bytes()), filename='sample_face.png', content_type='image/png')
        self.photo_ev = attach_evidence_file(c.id, self.citizen.id, fs)
        sub = submit_complaint(c.id, self.citizen.id)
        transition_case_status(sub.id, self.admin.id, 'under_review')
        transition_case_status(sub.id, self.admin.id, 'approved')
        self.case_b = sub

        # Approved Branch A case with composite sketch
        ca = create_draft_complaint(self.citizen.id)
        update_draft_complaint(ca.id, self.citizen.id, {
            'title': 'Composite Reconstruction Case',
            'category': 'Robbery',
            'incident_at': '2026-10-14T19:00',
            'location_address': 'Indiranagar 100ft Road',
            'narrative': 'Witness observed suspect briefly.',
            'facial_reference_type': 'none',
            'suspect_gender': 'Male',
            'suspect_approx_age': '28',
        })
        suba = submit_complaint(ca.id, self.citizen.id)
        transition_case_status(suba.id, self.admin.id, 'under_review')
        transition_case_status(suba.id, self.admin.id, 'approved')
        self.sketch_ev = save_case_artifact(
            complaint_id=suba.id,
            actor_id=self.citizen.id,
            file_bytes=_sample_face_png_bytes(),
            filename='sketch_sample.png',
            evidence_type='sketch',
            generation_method='composite_layers'
        )
        self.case_a = suba

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.ctx.pop()

    def _login(self, user):
        with self.client.session_transaction() as sess:
            sess['user_id'] = user.id
            sess['username'] = user.username
            sess['role'] = user.role
            sess['full_name'] = user.full_name

    def test_01_variations_get_opens_simplified_form_without_generating(self):
        """Step 3 Simplification: GET /variations renders simple options without Sections A-H, count selector, or auto-gen."""
        self._login(self.citizen)
        before_count = self.case_b.evidence.count()
        with patch('app.generate_face_variations') as mock_gen:
            resp = self.client.get(f'/cases/{self.case_b.id}/variations')
            self.assertEqual(resp.status_code, 200)
            html = resp.data.decode('utf-8')
            self.assertIn('Face Appearance Variations Studio', html)
            self.assertIn('Hair Appearance', html)
            self.assertIn('Facial Hair', html)
            self.assertIn('Eyewear / Spectacles', html)
            self.assertIn('Generate Variation', html)
            self.assertIn('Back to Case Workspace', html)
            # Removed complex controls must NOT be present
            self.assertNotIn('Modify Section', html)
            self.assertNotIn('variationCountSelect', html)
            self.assertNotIn('Compare Variations', html)
            mock_gen.assert_not_called()
        self.assertEqual(self.case_b.evidence.count(), before_count)

    def test_02_variations_single_output_regenerate_save_and_poster_integration(self):
        """Step 3 Simplification: Generates strictly ONE variation, supports Regenerate & Save and Use in Poster cleanly."""
        self._login(self.citizen)
        before_count = self.case_b.evidence.count()

        # Unmodified submit refuses meaningless no-op generation
        resp_noop = self.client.post(f'/cases/{self.case_b.id}/variations', data={
            'action': 'generate',
            'hair_style': 'Keep Original',
            'facial_hair': 'Keep Original',
            'spectacles': 'Keep Original',
            'age_delta': '0',
            'headwear': 'None'
        })
        self.assertEqual(resp_noop.status_code, 200)
        self.assertIn(b'Please select at least one appearance modification', resp_noop.data)
        self.assertEqual(self.case_b.evidence.count(), before_count)

        # Valid single-variation generation
        resp_gen = self.client.post(f'/cases/{self.case_b.id}/variations', data={
            'action': 'generate',
            'hair_style': 'Curly',
            'facial_hair': 'Full Beard',
            'spectacles': 'Thin Wireframe Glasses',
            'age_delta': '10',
            'headwear': 'None'
        })
        self.assertEqual(resp_gen.status_code, 200)
        html = resp_gen.data.decode('utf-8')
        self.assertIn('1 Generated Output', html)
        self.assertIn('Original Facial Image', html)
        self.assertIn('Generated Variation', html)
        self.assertIn('Save and Use in Poster', html)
        self.assertIn('Regenerate', html)

        # Inspect session batch: strictly ONE variation
        with self.client.session_transaction() as sess:
            batches = sess.get('last_variation_batches') or {}
            self.assertEqual(len(batches), 1)
            batch_id = next(iter(batches.keys()))
            var_obj = batches[batch_id]['variation']
            fname = var_obj['filename']

        # Regenerate produces 1 updated staged variation cleanly
        resp_regen = self.client.post(f'/cases/{self.case_b.id}/variations', data={
            'action': 'regenerate',
            'hair_style': 'Curly',
            'facial_hair': 'Full Beard',
            'spectacles': 'Thin Wireframe Glasses',
            'age_delta': '10',
            'headwear': 'None'
        })
        self.assertEqual(resp_regen.status_code, 200)
        self.assertIn(b'1 Generated Output', resp_regen.data)
        with self.client.session_transaction() as sess:
            batches = sess.get('last_variation_batches') or {}
            latest_batch_id = list(batches.keys())[-1]
            latest_var = batches[latest_batch_id]['variation']
            latest_fname = latest_var['filename']

        # Save and Use in Poster saves ONCE and redirects to Step 4 Poster with variation selected
        resp_poster_redir = self.client.post(f'/cases/{self.case_b.id}/variations', data={
            'action': 'save_and_use_poster',
            'batch_id': latest_batch_id,
            'selected_variation_filename': latest_fname,
            'variation_summary': latest_var['summary']
        }, follow_redirects=False)
        self.assertEqual(resp_poster_redir.status_code, 302)
        self.assertIn(f'/cases/{self.case_b.id}/poster', resp_poster_redir.headers['Location'])
        self.assertEqual(self.case_b.evidence.count(), before_count + 1)

        # Repeat submission deduplicates against saved_variation_map without creating duplicate rows
        resp_dup = self.client.post(f'/cases/{self.case_b.id}/variations', data={
            'action': 'save_and_use_poster',
            'batch_id': latest_batch_id,
            'selected_variation_filename': latest_fname,
            'variation_summary': latest_var['summary']
        }, follow_redirects=False)
        self.assertEqual(resp_dup.status_code, 302)
        self.assertEqual(self.case_b.evidence.count(), before_count + 1)

        # Follow Step 4 URL: verify BOTH Variation and Original Image are available and distinguishable
        poster_resp = self.client.get(resp_poster_redir.headers['Location'])
        self.assertEqual(poster_resp.status_code, 200)
        poster_html = poster_resp.data.decode('utf-8')
        self.assertIn('Variation', poster_html)
        self.assertIn('Authentic Photo', poster_html)
        self.assertIn('Navy hooded sweatshirt', poster_html)

    def test_03_parse_config_preserves_unselected_sections(self):
        """Engine Rule: unselected sections stay strictly at Keep Original."""
        cfg = fv.parse_and_validate_config({
            'hair_style': 'Curly',
            'eye_color': 'Blue',
            'nose_width': 'Wide',
            'spectacles': 'Dark Acetate Glasses',
            'age_delta': 15,
            'modified_sections': ['F']
        })
        self.assertEqual(cfg['hair_style'], 'Curly')
        self.assertEqual(cfg['eye_color'], 'Keep Original')
        self.assertEqual(cfg['nose_width'], 'Keep Original')
        self.assertEqual(cfg['glasses'], 'without_glasses')
        self.assertEqual(cfg['age_delta'], 0)

    def test_04_simplified_complaint_wizard_omits_detailed_breakdown(self):
        """Suspect Description Simplification: Step 3 retains concise fields and omits Sections A-H collapse."""
        self._login(self.citizen)
        draft = create_draft_complaint(self.citizen.id)
        resp = self.client.get(f'/complaints/{draft.id}/edit?step=3')
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode('utf-8')
        self.assertIn('Step 3: Suspect Description', html)
        self.assertIn('name="suspect_approx_age"', html)
        self.assertIn('name="suspect_clothing"', html)
        self.assertNotIn('detailedPhysicalProfileCollapse', html)
        self.assertNotIn('Modify Section A', html)

    def test_05_poster_generation_pdf_png_wrapping_edit_and_approval_gating(self):
        """Step 4 Poster Studio: GET pre-fills cleanly; POST generates valid A4 PDF & PNG, Edit reload, Admin gating."""
        self._login(self.citizen)
        with patch('app.generate_poster_pdf') as mock_pdf:
            get_resp = self.client.get(f'/cases/{self.case_b.id}/poster')
            self.assertEqual(get_resp.status_code, 200)
            self.assertIn(b'MG Road Metro Station, Bengaluru', get_resp.data)
            self.assertIn(b'Navy hooded sweatshirt', get_resp.data)
            mock_pdf.assert_not_called()

        long_desc = "SAMPLE SUBJECT DESCRIPTION: " + ("Last seen near metro exit wearing a navy jacket and spectacles. " * 6)
        resp = self.client.post(f'/cases/{self.case_b.id}/poster', data={
            'action': 'generate',
            'selected_evidence_id': str(self.photo_ev.id),
            'poster_type': 'Missing Person',
            'poster_title': 'SAMPLE MISSING PERSON NOTICE',
            'template_id': '2',
            'bg_color': '#fffbeb',
            'text_color': '#1e293b',
            'issue_date': '27/12/2026',
            'full_name': 'SAMPLE CITIZEN DOE',
            'alias_name': 'Sam',
            'approx_age': '32',
            'gender': 'Male',
            'height': '5 ft 10 in',
            'scars': 'Left eyebrow scar',
            'last_known_clothing': 'Navy jacket, grey trousers',
            'case_description': long_desc,
            'police_station': 'Central Sample Precinct',
            'investigating_officer': 'Inspector Sample',
            'official_phone': '+91 80000 00000',
            'official_email': 'sample@precinct.example',
        })
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'SAMPLE MISSING PERSON NOTICE', resp.data)

        poster_ev = self.case_b.evidence.filter_by(evidence_type='poster').order_by(ComplaintEvidence.created_at.desc()).first()
        self.assertIsNotNone(poster_ev)
        self.assertEqual(poster_ev.access_level, 'internal')

        # Other citizen cannot download internal poster PDF or PNG
        self._login(self.other)
        self.assertEqual(self.client.get(f'/cases/{self.case_b.id}/poster/{poster_ev.id}/download').status_code, 403)
        self.assertEqual(self.client.get(f'/cases/{self.case_b.id}/poster/{poster_ev.id}/download-png').status_code, 403)

        # Owner can download PDF and PNG & reload into Edit mode
        self._login(self.citizen)
        pdf_dl = self.client.get(f'/cases/{self.case_b.id}/poster/{poster_ev.id}/download')
        self.assertEqual(pdf_dl.status_code, 200)
        self.assertTrue(pdf_dl.data.startswith(b'%PDF'))

        png_dl = self.client.get(f'/cases/{self.case_b.id}/poster/{poster_ev.id}/download-png')
        self.assertEqual(png_dl.status_code, 200)
        self.assertTrue(png_dl.data.startswith(b'\x89PNG'))

        edit_page = self.client.get(f'/cases/{self.case_b.id}/poster?edit_poster_id={poster_ev.id}')
        self.assertEqual(edit_page.status_code, 200)
        self.assertIn(b'SAMPLE CITIZEN DOE', edit_page.data)
        self.assertIn(b'Central Sample Precinct', edit_page.data)

        # Public distribution blocked until Admin approves
        self.assertEqual(self.client.get(f'/public/cases/{self.case_b.id}/posters/{poster_ev.id}').status_code, 403)
        approve_poster_for_distribution(self.case_b.id, poster_ev.id, self.admin.id)
        pub_pdf = self.client.get(f'/public/cases/{self.case_b.id}/posters/{poster_ev.id}')
        self.assertEqual(pub_pdf.status_code, 200)
        self.assertTrue(pub_pdf.data.startswith(b'%PDF'))

    def test_06_global_collapsible_sidebar_and_sketch_workspace(self):
        """Global Sidebar & Sketch Studio: shared sidebar collapse toggle present across core pages & sketch studio centered."""
        self._login(self.citizen)
        for path in ('/home', f'/cases/{self.case_a.id}/workspace', f'/cases/{self.case_a.id}/sketch', f'/cases/{self.case_b.id}/variations', f'/cases/{self.case_b.id}/poster'):
            r = self.client.get(path)
            self.assertEqual(r.status_code, 200)
            body = r.data.decode('utf-8')
            self.assertIn('id="sidebarCollapseToggle"', body)
            self.assertIn('window.ThirdEyeSidebar', body)

        sketch_html = self.client.get(f'/cases/{self.case_a.id}/sketch').data.decode('utf-8')
        self.assertIn('sketch-center-shell', sketch_html)
        self.assertIn('toggleSidebarDesktopBtn', sketch_html)
        self.assertIn('id="undoBtn"', sketch_html)
        self.assertIn('id="redoBtn"', sketch_html)
        self.assertIn('id="zoomInBtn"', sketch_html)


if __name__ == '__main__':
    unittest.main(verbosity=2)
