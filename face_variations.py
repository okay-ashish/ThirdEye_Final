"""
ThirdEye Forensic Biometric System — Phase 4.2
Face Variations: Geometry-Aware Realism & Seamless Appearance Replacement

Architecture:
  1. Standardized Image Loading & Multi-tier Robust Landmark Extraction
  2. Anatomical Cranial Geometry Analysis:
     - Head roll/tilt angle theta, eye axis unit vectors (u_par, u_perp)
     - Trichion (forehead hairline center), Vertex (cranial apex), Parietal crests
     - Temple crests, Gonion angles, Mandibular contour, Philtrum, Vermilion border
     - Local skin sampling (forehead/cheek in LAB space) & Ambient background sampling
  3. Original Feature Removal & Suppression:
     - Outer hair flare suppression smoothly blended into background
     - Clean face polygon strictly preserving eyes, nose, lips, and facial proportions
  4. Person-Specific Appearance Synthesis:
     - Piecewise Affine / Delaunay Mesh Warping adapting hairstyle to skull contour and head tilt
     - Controlled Hair Lengths (Short hugs ears, Curly frames jaw, Wavy/Long flow to collar)
     - Anatomical 3D Shaded Cranial Dome for Bald reconstruction with pore texture & forehead fade
     - Clean Shave with full lower-face & moustache inpainting, LAB color matching, and skin grain
     - Jaw-conforming Full Beard with anti-halo fringe tinting & philtrum-aligned Moustache
     - Cap seated strictly on cranial vault above brows (visor shadow + hair-under-cap layering)
     - Royal Turban wrapping naturally around parietal contour
  5. Independent Age Adjustment (-20 to +20)
  6. Single Output Workflow (One Primary Appearance Variation only, session-scoped lifecycle)
"""

import os
import time
import uuid
import logging
import cv2
import numpy as np
import scipy.spatial
from PIL import Image
from face_reconstruction import detect_landmarks_robust

logger = logging.getLogger(__name__)

# Model paths for Phase 4.4
PARSER_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'face_parsing', 'efficientnet_b0.onnx')
FRAN_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'face_reaging', 'face_reaging.onnx')

_GLOBAL_PARSER_SESSION = None
_GLOBAL_FRAN_SESSION = None

def get_face_parser_session():
    """Returns cached singleton ONNX session for BiSeNet face parsing (CPU)."""
    global _GLOBAL_PARSER_SESSION
    if _GLOBAL_PARSER_SESSION is None and os.path.exists(PARSER_MODEL_PATH):
        try:
            import onnxruntime as ort
            _GLOBAL_PARSER_SESSION = ort.InferenceSession(PARSER_MODEL_PATH, providers=['CPUExecutionProvider'])
            logger.info("BiSeNet EfficientNet-B0 face parser ONNX loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load BiSeNet parser: {e}")
    return _GLOBAL_PARSER_SESSION

def get_fran_session():
    """Returns cached singleton ONNX session for FRAN face re-aging (CPU)."""
    global _GLOBAL_FRAN_SESSION
    if _GLOBAL_FRAN_SESSION is None and os.path.exists(FRAN_MODEL_PATH):
        try:
            import onnxruntime as ort
            _GLOBAL_FRAN_SESSION = ort.InferenceSession(FRAN_MODEL_PATH, providers=['CPUExecutionProvider'])
            logger.info("FRAN face re-aging ONNX loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load FRAN model: {e}")
    return _GLOBAL_FRAN_SESSION

def run_face_parser_segmentation(bgr_img):
    """
    Runs BiSeNet ONNX face parser (EfficientNet-B0) on standardized face image.
    Returns 2D uint8 segmentation mask (H, W) with CelebAMask-HQ 19 classes:
      0: background, 1: skin, 2: l_brow, 3: r_brow, 4: l_eye, 5: r_eye,
      6: eye_g, 7: l_ear, 8: r_ear, 9: ear_r, 10: nose, 11: mouth,
      12: u_lip, 13: l_lip, 14: neck, 15: neck_l, 16: cloth, 17: hair, 18: hat
    Returns None if model is unavailable or on failure.
    """
    sess = get_face_parser_session()
    if sess is None:
        return None
    try:
        orig_h, orig_w = bgr_img.shape[:2]
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))
        arr = np.expand_dims(arr, 0)

        inp_name = sess.get_inputs()[0].name
        outs = sess.run(None, {inp_name: arr})
        logits = outs[0][0] # (19, 256, 256)
        seg_256 = np.argmax(logits, axis=0).astype(np.uint8)
        seg = cv2.resize(seg_256, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        return seg
    except Exception as e:
        logger.warning(f"Error during face parsing inference: {e}")
        return None

# -------------------------------------------------------------------------
# CONFIGURATION DEFINITIONS
# -------------------------------------------------------------------------

SUPPORTED_HAIR_STYLES = [
    'Keep Original',
    'Short',
    'Long',
    'Straight',
    'Wavy',
    'Curly',
    'Bald'
]

SUPPORTED_FACIAL_HAIR = [
    'Keep Original',
    'Clean Shaven',
    'Light Stubble',
    'Heavy Stubble',
    'Moustache',
    'Full Beard',
    'Beard + Moustache'
]

SUPPORTED_HEADWEAR = [
    'None',
    'Cap',
    'Turban'
]

SUPPORTED_GLASSES = [
    'without_glasses',
    'with_glasses',
    'Without glasses',
    'With glasses',
    'Keep Original',
    'Thin Wireframe Glasses',
    'Dark Acetate Glasses',
    'Sunglasses / Tinted'
]

SUPPORTED_AGE_APPEARANCES = [
    'Younger appearance',
    'Similar age appearance',
    'Older appearance',
    'younger',
    'similar',
    'older'
]

VALID_AGE_DELTAS = [-20, -15, -10, -5, 0, 5, 10, 15, 20]

DEFAULT_APPEARANCE_CONFIG = {
    'hair_style': 'Keep Original',
    'facial_hair': 'Keep Original',
    'current_age': 25,
    'age_delta': 0,
    'target_age': 25,
    'glasses': 'without_glasses',
    'headwear': 'None',
    # Extended Sections A-H visual synthesis controls (default: preserve original)
    'gender': 'Keep Original',
    'skin_tone': 'Keep Original',
    'complexion': 'Keep Original',
    'face_shape': 'Keep Original',
    'forehead_shape': 'Keep Original',
    'jawline': 'Keep Original',
    'chin_shape': 'Keep Original',
    'cheek_structure': 'Keep Original',
    'cheekbones': 'Keep Original',
    'eye_shape': 'Keep Original',
    'eye_color': 'Keep Original',
    'eye_size': 'Keep Original',
    'eye_spacing': 'Keep Original',
    'eyebrow_shape': 'Keep Original',
    'eyebrow_thickness': 'Keep Original',
    'eyebrow_color': 'Keep Original',
    'eyelashes': 'Keep Original',
    'nose_shape': 'Keep Original',
    'nose_length': 'Keep Original',
    'nose_width': 'Keep Original',
    'nose_bridge': 'Keep Original',
    'nostril_shape': 'Keep Original',
    'lip_shape': 'Keep Original',
    'lip_thickness': 'Keep Original',
    'mouth_width': 'Keep Original',
    'upper_lip': 'Keep Original',
    'lower_lip': 'Keep Original',
    'hair_color': 'Keep Original',
    'hair_length': 'Keep Original',
    'hair_texture': 'Keep Original',
    'hairline': 'Keep Original',
    'baldness': 'Keep Original',
    'beard': 'Keep Original',
    'beard_style': 'Keep Original',
    'moustache': 'Keep Original',
    'moustache_style': 'Keep Original',
    'sideburns': 'Keep Original',
    'ear_shape': 'Keep Original',
    'ear_size': 'Keep Original',
    'spectacles': 'Keep Original',
    'scars': 'None',
    'moles': 'None',
    'birthmarks': 'None',
    'tattoos': 'None',
    'wrinkles': 'Keep Original',
    'modified_sections': None,  # Optional set/list of sections A-H enabled for modification
}

ASSET_PHOTO_DIR = os.path.join(os.path.dirname(__file__), 'static', 'variation_assets_photo')
ASSET_DIR = os.path.join(os.path.dirname(__file__), 'static', 'variation_assets')

def get_asset_path(filename):
    """
    Phase 4.6: Prefers high-resolution photographic appearance assets in
    static/variation_assets_photo/, falling back gracefully to static/variation_assets/.
    """
    photo_path = os.path.join(ASSET_PHOTO_DIR, filename)
    if os.path.exists(photo_path):
        return photo_path
    fallback_path = os.path.join(ASSET_DIR, filename)
    if os.path.exists(fallback_path):
        return fallback_path
    return photo_path



# -------------------------------------------------------------------------
# STAGE 1: IMAGE LOADING & STANDARDIZATION
# -------------------------------------------------------------------------

def load_and_standardize_image(image_input, max_dimension=750):
    """
    Decodes image input from file path, numpy array, or PIL Image.
    Scales to max_dimension for optimal CPU performance while preserving aspect ratio.
    """
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Input image not found: {image_input}")
        bgr = cv2.imread(image_input)
        if bgr is None:
            raise ValueError(f"Could not decode image file: {image_input}")
    elif isinstance(image_input, np.ndarray):
        bgr = image_input.copy()
        if len(bgr.shape) == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        elif len(bgr.shape) == 3 and bgr.shape[2] == 4:
            alpha = bgr[:, :, 3].astype(np.float32) / 255.0
            white = np.ones_like(bgr[:, :, :3], dtype=np.float32) * 255.0
            bgr = (bgr[:, :, :3] * alpha[:, :, np.newaxis] + white * (1.0 - alpha[:, :, np.newaxis])).astype(np.uint8)
    elif isinstance(image_input, Image.Image):
        bgr = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    h, w = bgr.shape[:2]
    if max(h, w) > max_dimension:
        scale = max_dimension / float(max(h, w))
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return bgr


# -------------------------------------------------------------------------
# STAGE 2: GEOMETRY & LANDMARK EXTRACTION
# -------------------------------------------------------------------------

def get_landmarks(bgr_img):
    """
    Robust landmark detector with multi-tier fallback.
    Returns 68-point dictionary or None if no face detected.
    """
    if bgr_img is None or bgr_img.size == 0:
        return None

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < 8.0:
        return None

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    try:
        lm, tier = detect_landmarks_robust(rgb)
        if tier == 'synthetic_geometry':
            import face_recognition
            locs = face_recognition.face_locations(rgb)
            if not locs:
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                face_cascade = cv2.CascadeClassifier(cascade_path)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                if len(faces) == 0:
                    return None
        return lm
    except Exception:
        return None


def extract_face_geometry(bgr):
    """
    Comprehensive anatomical cranial and facial geometry analysis for Phase 4.2.
    Computes head roll/tilt angle theta, eye axis vectors (u_par, u_perp),
    Trichion hairline center, Vertex cranial apex, Parietal crests,
    Mandibular angles, Philtrum, and sampled skin and background palettes.
    """
    h, w = bgr.shape[:2]
    lm = get_landmarks(bgr)
    if lm is None:
        return None

    chin = np.array(lm['chin'], dtype=np.float32)
    l_brow = np.array(lm['left_eyebrow'], dtype=np.float32)
    r_brow = np.array(lm['right_eyebrow'], dtype=np.float32)
    brows = np.vstack([l_brow, r_brow])

    l_eye = np.array(lm['left_eye'], dtype=np.float32)
    r_eye = np.array(lm['right_eye'], dtype=np.float32)
    eyes = np.vstack([l_eye, r_eye])

    nose_tip = np.array(lm['nose_tip'], dtype=np.float32)
    top_lip = np.array(lm['top_lip'], dtype=np.float32)
    bottom_lip = np.array(lm['bottom_lip'], dtype=np.float32)
    lips = np.vstack([top_lip, bottom_lip])

    pupil_L = np.mean(l_eye, axis=0)
    pupil_R = np.mean(r_eye, axis=0)

    d_eye = pupil_R - pupil_L
    angle = float(np.arctan2(d_eye[1], d_eye[0]))
    u_par = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
    u_perp = np.array([-np.sin(angle), np.cos(angle)], dtype=np.float32)

    temple_L = chin[0]
    temple_R = chin[16]
    ear_L = chin[1]
    ear_R = chin[15]
    gonion_L = chin[4]
    gonion_R = chin[12]
    chin_tip = chin[8]

    nasion = (np.mean(l_brow, axis=0) + np.mean(r_brow, axis=0)) / 2.0
    mid_brow = np.mean(brows, axis=0)
    subnasale = nose_tip[2] if len(nose_tip) >= 3 else nose_tip[-1]
    philtrum = (subnasale + top_lip[3]) / 2.0
    mouth_L = top_lip[0]
    mouth_R = top_lip[6]

    fh = float(np.dot(chin_tip - mid_brow, u_perp))
    if fh < 20.0:
        fh = float(np.linalg.norm(chin_tip - mid_brow))
    fw = float(np.linalg.norm(temple_R - temple_L))

    hairline_C = nasion - (0.32 * fh) * u_perp
    apex = nasion - (0.68 * fh) * u_perp

    brow_y = int(np.mean(brows[:, 1]))
    chin_y = int(np.max(chin[:, 1]))
    left_x = int(np.min(chin[:, 0]))
    right_x = int(np.max(chin[:, 0]))
    mid_x = (left_x + right_x) // 2
    hairline_y = max(0, int(hairline_C[1]))
    apex_y = max(0, int(apex[1]))
    nose_base_y = int(np.max(nose_tip[:, 1]))

    # Forehead skin sampling
    sample_y = int(np.clip(nasion[1] - 0.15 * fh * u_perp[1], 0, h - 1))
    sample_x = int(np.clip(nasion[0] - 0.15 * fh * u_perp[0], 0, w - 1))
    patch = bgr[max(0, sample_y - 12):min(h, sample_y + 12), max(0, sample_x - 16):min(w, sample_x + 16)]
    if patch.size > 0:
        skin_bgr = np.median(patch, axis=(0, 1)).astype(np.float32)
    else:
        skin_bgr = np.array([160.0, 190.0, 220.0], dtype=np.float32)

    # Ambient background sampling
    c1 = bgr[:max(10, int(sample_y // 2)), :max(10, int(w * 0.15))]
    c2 = bgr[:max(10, int(sample_y // 2)), min(w - 10, int(w * 0.85)):]
    corners = []
    if c1.size > 0: corners.append(c1.reshape(-1, 3))
    if c2.size > 0: corners.append(c2.reshape(-1, 3))
    if corners:
        bg_bgr = np.median(np.vstack(corners), axis=0).astype(np.float32)
    else:
        bg_bgr = np.array([240.0, 240.0, 240.0], dtype=np.float32)

    return {
        'h': h, 'w': w,
        'chin': chin,
        'brows': brows, 'l_brow': l_brow, 'r_brow': r_brow,
        'eyes': eyes, 'l_eye': l_eye, 'r_eye': r_eye,
        'nose_tip': nose_tip, 'subnasale': subnasale, 'philtrum': philtrum,
        'lips': lips, 'top_lip': top_lip, 'bottom_lip': bottom_lip,
        'mouth_L': mouth_L, 'mouth_R': mouth_R,
        'pupil_L': pupil_L, 'pupil_R': pupil_R,
        'temple_L': temple_L, 'temple_R': temple_R,
        'ear_L': ear_L, 'ear_R': ear_R,
        'gonion_L': gonion_L, 'gonion_R': gonion_R,
        'chin_tip': chin_tip,
        'nasion': nasion, 'mid_brow': mid_brow,
        'hairline_C': hairline_C, 'apex': apex,
        'brow_y': brow_y, 'chin_y': chin_y,
        'fh': fh, 'fw': fw,
        'left_x': left_x, 'right_x': right_x, 'mid_x': mid_x,
        'hairline_y': hairline_y, 'apex_y': apex_y, 'nose_base_y': nose_base_y,
        'angle': angle,
        'u_par': u_par, 'u_perp': u_perp,
        'skin_bgr': skin_bgr, 'bg_bgr': bg_bgr
    }


def get_color_palette(bgr, geom):
    """
    Returns sampled forehead skin tone and ambient background tone.
    """
    return geom['skin_bgr'], geom['bg_bgr']


# -------------------------------------------------------------------------
# STAGE 2.5: ANATOMICAL REGION SEGMENTATION MAP (PHASE 4.3)
# -------------------------------------------------------------------------

def build_anatomical_region_map(bgr, geom):
    """
    Phase 4.3: Constructs explicit, multi-region anatomical segmentation masks (Section 3):
      1. face_skin        2. forehead        3. scalp_head      4. hair
      5. left_eyebrow     6. right_eyebrow   7. left_eye        8. right_eye
      9. nose            10. mouth_lips     11. moustache_region 12. beard_jaw_region
     13. left_cheek      14. right_cheek    15. chin           16. ears
     17. neck            18. background
    """
    h, w = geom['h'], geom['w']
    fh, fw = geom['fh'], geom['fw']
    u_par, u_perp = geom['u_par'], geom['u_perp']

    chin = geom['chin']
    l_brow = geom['l_brow']
    r_brow = geom['r_brow']
    brows = geom['brows']
    l_eye = geom['l_eye']
    r_eye = geom['r_eye']
    eyes = geom['eyes']
    nose_tip = geom['nose_tip']
    lips = geom['lips']
    top_lip = geom['top_lip']
    bottom_lip = geom['bottom_lip']
    mouth_L = geom['mouth_L']
    mouth_R = geom['mouth_R']
    subnasale = geom['subnasale']
    chin_tip = geom['chin_tip']
    hairline_C = geom['hairline_C']
    apex = geom['apex']
    temple_L = geom['temple_L']
    temple_R = geom['temple_R']
    ear_L = geom['ear_L']
    ear_R = geom['ear_R']
    gonion_L = geom['gonion_L']
    gonion_R = geom['gonion_R']
    mid_brow = geom['mid_brow']
    nasion = geom['nasion']

    masks = {}

    def empty():
        return np.zeros((h, w), dtype=np.float32)

    # ---------------------------------------------------------------------
    # PRIMARY: BiSeNet ONNX Face Parser (19-Class Segmentation)
    # ---------------------------------------------------------------------
    seg = run_face_parser_segmentation(bgr)
    if seg is not None and np.any(np.isin(seg, [1, 17])):
        # Authoritative parser masks
        masks['hair'] = cv2.GaussianBlur((seg == 17).astype(np.float32), (5, 5), 1.0)
        masks['face_skin'] = cv2.GaussianBlur((seg == 1).astype(np.float32), (5, 5), 1.0)
        masks['left_eyebrow'] = cv2.GaussianBlur((seg == 2).astype(np.float32), (5, 5), 1.0)
        masks['right_eyebrow'] = cv2.GaussianBlur((seg == 3).astype(np.float32), (5, 5), 1.0)
        masks['left_eye'] = (seg == 4).astype(np.float32)
        masks['right_eye'] = (seg == 5).astype(np.float32)
        masks['nose'] = cv2.GaussianBlur((seg == 10).astype(np.float32), (5, 5), 1.0)
        masks['mouth_lips'] = np.isin(seg, [11, 12, 13]).astype(np.float32)
        masks['ears'] = cv2.GaussianBlur(np.isin(seg, [7, 8]).astype(np.float32), (5, 5), 1.0)
        masks['neck'] = cv2.GaussianBlur((seg == 14).astype(np.float32), (5, 5), 1.0)
        masks['background'] = cv2.GaussianBlur((seg == 0).astype(np.float32), (5, 5), 1.0)

        # Anatomical sub-regions derived with landmark guidance
        brow_y = float(mid_brow[1])
        forehead_mask = ((seg == 1) & (np.arange(h)[:, None] < (brow_y + 0.05 * fh))).astype(np.float32)
        masks['forehead'] = cv2.GaussianBlur(forehead_mask, (7, 7), 1.5)
        masks['scalp_head'] = masks['hair'].copy()

        # Moustache space (strictly excluding lips)
        m = empty()
        moust_poly = np.array([
            subnasale - (0.01 * fh) * u_perp,
            mouth_L + (0.02 * fh) * u_perp,
            geom['top_lip'][3] - (0.005 * fh) * u_perp,
            mouth_R + (0.02 * fh) * u_perp
        ], dtype=np.float32)
        cv2.fillPoly(m, [cv2.convexHull(np.int32(moust_poly))], 1.0)
        m[masks['mouth_lips'] > 0.1] = 0.0
        masks['moustache_region'] = cv2.GaussianBlur(m, (5, 5), 1.2)

        # Chin
        m = empty()
        chin_center = chin_tip - 0.06 * fh * u_perp
        cv2.circle(m, (int(chin_center[0]), int(chin_center[1])), int(0.12 * fw), 1.0, -1)
        m[masks['mouth_lips'] > 0.1] = 0.0
        masks['chin'] = cv2.GaussianBlur(m, (11, 11), 3.0)

        # Beard / jawline
        m = empty()
        jaw_pts = chin[3:14]
        sub_jaw = [pt + 0.08 * fh * u_perp for pt in jaw_pts]
        beard_poly = np.vstack([jaw_pts, sub_jaw[::-1]])
        cv2.fillPoly(m, [np.int32(beard_poly)], 1.0)
        m[masks['mouth_lips'] > 0.1] = 0.0
        masks['beard_jaw_region'] = cv2.GaussianBlur(m, (11, 11), 3.5)

        # Cheeks
        l_eye_bot = l_eye[4]
        cheek_L_poly = np.array([
            l_eye_bot + 0.04 * fh * u_perp,
            subnasale - 0.04 * fw * u_par,
            mouth_L,
            gonion_L + 0.02 * fh * u_perp,
            temple_L + 0.05 * fh * u_perp
        ], dtype=np.float32)
        m = empty()
        cv2.fillPoly(m, [cv2.convexHull(np.int32(cheek_L_poly))], 1.0)
        m[masks['left_eye'] > 0.3] = 0.0
        m[masks['nose'] > 0.3] = 0.0
        m[masks['mouth_lips'] > 0.3] = 0.0
        masks['left_cheek'] = cv2.GaussianBlur(m, (15, 15), 4.0)

        r_eye_bot = r_eye[4]
        cheek_R_poly = np.array([
            r_eye_bot + 0.04 * fh * u_perp,
            subnasale + 0.04 * fw * u_par,
            mouth_R,
            gonion_R + 0.02 * fh * u_perp,
            temple_R + 0.05 * fh * u_perp
        ], dtype=np.float32)
        m = empty()
        cv2.fillPoly(m, [cv2.convexHull(np.int32(cheek_R_poly))], 1.0)
        m[masks['right_eye'] > 0.3] = 0.0
        m[masks['nose'] > 0.3] = 0.0
        m[masks['mouth_lips'] > 0.3] = 0.0
        masks['right_cheek'] = cv2.GaussianBlur(m, (15, 15), 4.0)

        masks['skin'] = masks['face_skin']
        return masks

    # ---------------------------------------------------------------------
    # FALLBACK: Anatomical Landmark Geometry Spline Mapper (Phase 4.3)
    # ---------------------------------------------------------------------

    # 1. Left Eyebrow
    m = empty()
    cv2.fillPoly(m, [cv2.convexHull(np.int32(l_brow))], 1.0)
    masks['left_eyebrow'] = cv2.GaussianBlur(m, (5, 5), 1.0)

    # 2. Right Eyebrow
    m = empty()
    cv2.fillPoly(m, [cv2.convexHull(np.int32(r_brow))], 1.0)
    masks['right_eyebrow'] = cv2.GaussianBlur(m, (5, 5), 1.0)

    # 3. Left Eye
    m = empty()
    cv2.fillPoly(m, [cv2.convexHull(np.int32(l_eye))], 1.0)
    masks['left_eye'] = m

    # 4. Right Eye
    m = empty()
    cv2.fillPoly(m, [cv2.convexHull(np.int32(r_eye))], 1.0)
    masks['right_eye'] = m

    # 5. Nose
    m = empty()
    nose_poly = np.vstack([nasion, nose_tip])
    cv2.fillPoly(m, [cv2.convexHull(np.int32(nose_poly))], 1.0)
    masks['nose'] = cv2.GaussianBlur(m, (7, 7), 1.5)

    # 6. Mouth / Lips
    m = empty()
    cv2.fillPoly(m, [cv2.convexHull(np.int32(lips))], 1.0)
    masks['mouth_lips'] = m

    # Hairline arc for forehead & scalp
    hl_curve = []
    for deg in np.linspace(0, 180, 25):
        rad = np.radians(deg)
        pt = hairline_C + (0.46 * fw * np.cos(rad)) * u_par - (0.04 * fh * np.sin(rad)) * u_perp
        hl_curve.append(pt)
    hl_curve = np.array(hl_curve, dtype=np.float32)

    # 7. Forehead (between brows and hairline)
    m = empty()
    brow_curve = brows[np.argsort(brows[:, 0])]
    fh_poly = np.vstack([brow_curve, hl_curve[::-1]])
    cv2.fillPoly(m, [np.int32(fh_poly)], 1.0)
    m[masks['left_eyebrow'] > 0.4] = 0.0
    m[masks['right_eyebrow'] > 0.4] = 0.0
    masks['forehead'] = cv2.GaussianBlur(m, (9, 9), 2.0)

    # 8. Scalp / Head (cranial vault above hairline)
    m = empty()
    scalp_arc = []
    for deg in np.linspace(15, 165, 25):
        rad = np.radians(deg)
        pt = hairline_C + (0.48 * fw * np.cos(rad)) * u_par - (0.42 * fh * np.sin(rad)) * u_perp
        scalp_arc.append(pt)
    scalp_arc = np.array(scalp_arc, dtype=np.float32)
    scalp_poly = np.vstack([hl_curve, scalp_arc[::-1]])
    cv2.fillPoly(m, [np.int32(scalp_poly)], 1.0)
    masks['scalp_head'] = cv2.GaussianBlur(m, (11, 11), 3.0)

    # 9. Hair (overall hair envelope)
    m = empty()
    top_poly = np.array([
        [0, 0], [w, 0],
        [w, int(temple_R[1] + 0.15 * fh)],
        [int(temple_R[0] + 0.25 * fw), int(temple_R[1] + 0.15 * fh)],
        [int(hairline_C[0] + 0.46 * fw * u_par[0]), int(hairline_C[1] + 0.46 * fw * u_par[1])],
        [int(hairline_C[0] - 0.46 * fw * u_par[0]), int(hairline_C[1] - 0.46 * fw * u_par[1])],
        [int(temple_L[0] - 0.25 * fw), int(temple_L[1] + 0.15 * fh)],
        [0, int(temple_L[1] + 0.15 * fh)]
    ], dtype=np.int32)
    cv2.fillPoly(m, [top_poly], 1.0)
    face_poly = np.vstack([chin, hl_curve])
    cv2.fillPoly(m, [np.int32(face_poly)], 0.0)
    masks['hair'] = cv2.GaussianBlur(m, (15, 15), 5.0)

    # 10. Moustache Region (philtrum space)
    m = empty()
    moust_poly = np.array([
        subnasale - (0.01 * fh) * u_perp,
        mouth_L + (0.02 * fh) * u_perp,
        geom['top_lip'][3] - (0.005 * fh) * u_perp,
        mouth_R + (0.02 * fh) * u_perp
    ], dtype=np.float32)
    cv2.fillPoly(m, [cv2.convexHull(np.int32(moust_poly))], 1.0)
    m[masks['mouth_lips'] > 0.3] = 0.0
    masks['moustache_region'] = cv2.GaussianBlur(m, (5, 5), 1.2)

    # 11. Chin (mental prominence)
    m = empty()
    chin_center = chin_tip - 0.06 * fh * u_perp
    cv2.circle(m, (int(chin_center[0]), int(chin_center[1])), int(0.12 * fw), 1.0, -1)
    m[masks['mouth_lips'] > 0.3] = 0.0
    masks['chin'] = cv2.GaussianBlur(m, (11, 11), 3.0)

    # 12. Beard / Jaw Region
    m = empty()
    jaw_pts = chin[3:14]
    sub_jaw = [pt + 0.08 * fh * u_perp for pt in jaw_pts]
    beard_poly = np.vstack([jaw_pts, sub_jaw[::-1]])
    cv2.fillPoly(m, [np.int32(beard_poly)], 1.0)
    m[masks['mouth_lips'] > 0.3] = 0.0
    masks['beard_jaw_region'] = cv2.GaussianBlur(m, (11, 11), 3.5)

    # 13. Left Cheek
    m = empty()
    l_eye_bot = l_eye[4]
    cheek_L_poly = np.array([
        l_eye_bot + 0.04 * fh * u_perp,
        subnasale - 0.04 * fw * u_par,
        mouth_L,
        gonion_L + 0.02 * fh * u_perp,
        temple_L + 0.05 * fh * u_perp
    ], dtype=np.float32)
    cv2.fillPoly(m, [cv2.convexHull(np.int32(cheek_L_poly))], 1.0)
    m[masks['left_eye'] > 0.3] = 0.0
    m[masks['nose'] > 0.3] = 0.0
    m[masks['mouth_lips'] > 0.3] = 0.0
    masks['left_cheek'] = cv2.GaussianBlur(m, (15, 15), 4.0)

    # 14. Right Cheek
    m = empty()
    r_eye_bot = r_eye[4]
    cheek_R_poly = np.array([
        r_eye_bot + 0.04 * fh * u_perp,
        subnasale + 0.04 * fw * u_par,
        mouth_R,
        gonion_R + 0.02 * fh * u_perp,
        temple_R + 0.05 * fh * u_perp
    ], dtype=np.float32)
    cv2.fillPoly(m, [cv2.convexHull(np.int32(cheek_R_poly))], 1.0)
    m[masks['right_eye'] > 0.3] = 0.0
    m[masks['nose'] > 0.3] = 0.0
    m[masks['mouth_lips'] > 0.3] = 0.0
    masks['right_cheek'] = cv2.GaussianBlur(m, (15, 15), 4.0)

    # 15. Ears
    m = empty()
    cv2.circle(m, (int(ear_L[0]), int(ear_L[1])), int(0.10 * fw), 1.0, -1)
    cv2.circle(m, (int(ear_R[0]), int(ear_R[1])), int(0.10 * fw), 1.0, -1)
    masks['ears'] = cv2.GaussianBlur(m, (11, 11), 3.0)

    # 16. Neck
    m = empty()
    neck_pts = [pt + 0.25 * fh * u_perp for pt in chin[4:13]]
    neck_poly = np.vstack([chin[4:13], neck_pts[::-1]])
    cv2.fillPoly(m, [np.int32(neck_poly)], 1.0)
    masks['neck'] = cv2.GaussianBlur(m, (15, 15), 4.5)

    # 17. Face Skin
    m = np.clip(
        masks['forehead'] + masks['left_cheek'] + masks['right_cheek'] +
        masks['chin'] + masks['beard_jaw_region'] + masks['moustache_region'],
        0.0, 1.0
    )
    m[masks['left_eye'] > 0.2] = 0.0
    m[masks['right_eye'] > 0.2] = 0.0
    m[masks['left_eyebrow'] > 0.2] = 0.0
    m[masks['right_eyebrow'] > 0.2] = 0.0
    m[masks['mouth_lips'] > 0.2] = 0.0
    masks['face_skin'] = cv2.GaussianBlur(m, (9, 9), 2.0)

    # 18. Background
    m = np.ones((h, w), dtype=np.float32)
    m[masks['hair'] > 0.3] = 0.0
    m[masks['scalp_head'] > 0.3] = 0.0
    m[masks['face_skin'] > 0.3] = 0.0
    m[masks['neck'] > 0.3] = 0.0
    masks['background'] = cv2.GaussianBlur(m, (15, 15), 5.0)
    masks['skin'] = masks['face_skin']
    return masks


# -------------------------------------------------------------------------
# STAGE 3: WARPING ENGINE (PIECEWISE AFFINE VIA DELAUNAY)
# -------------------------------------------------------------------------

def warp_triangle(img1, img2, t1, t2):
    r1 = cv2.boundingRect(np.float32([t1]))
    r2 = cv2.boundingRect(np.float32([t2]))

    t1_rect = []
    t2_rect = []
    t2_rect_int = []

    for i in range(3):
        t1_rect.append(((t1[i][0] - r1[0]), (t1[i][1] - r1[1])))
        t2_rect.append(((t2[i][0] - r2[0]), (t2[i][1] - r2[1])))
        t2_rect_int.append((int(t2[i][0] - r2[0]), int(t2[i][1] - r2[1])))

    ch = img2.shape[2] if img2.ndim == 3 else 1
    mask = np.zeros((r2[3], r2[2], ch), dtype=np.float32)
    fill_val = tuple([1.0] * ch)
    cv2.fillConvexPoly(mask, np.int32(t2_rect_int), fill_val, 16, 0)

    x1_s = max(0, r1[0])
    y1_s = max(0, r1[1])
    x2_s = min(img1.shape[1], r1[0] + r1[2])
    y2_s = min(img1.shape[0], r1[1] + r1[3])
    img1_rect = img1[y1_s:y2_s, x1_s:x2_s]
    size = (r2[2], r2[3])

    if img1_rect.shape[0] <= 0 or img1_rect.shape[1] <= 0 or size[0] <= 0 or size[1] <= 0:
        return

    # Adjust local t1_rect if r1 was clamped at boundary
    if x1_s != r1[0] or y1_s != r1[1]:
        t1_rect = [((pt[0] + r1[0] - x1_s), (pt[1] + r1[1] - y1_s)) for pt in t1_rect]

    warp_mat = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
    img2_rect = cv2.warpAffine(img1_rect, warp_mat, size, None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    y1, y2 = r2[1], r2[1] + r2[3]
    x1, x2 = r2[0], r2[0] + r2[2]
    if y1 < 0 or x1 < 0 or y2 > img2.shape[0] or x2 > img2.shape[1]:
        return

    if ch == 1 and mask.ndim == 3:
        mask = mask[:, :, 0]
    img2[y1:y2, x1:x2] = img2[y1:y2, x1:x2] * (1 - mask) + img2_rect * mask


def piecewise_affine_warp(src_img, src_pts, dst_pts, out_shape):
    """
    Fast CPU Delaunay piecewise affine warping (~40ms).
    Triangulates destination geometry to ensure seamless, continuous coverage.
    """
    if len(out_shape) >= 3 and out_shape[2] == 3 and tuple(out_shape) == tuple(src_img.shape):
        out_img = src_img.copy()
    else:
        out_img = np.zeros(out_shape, dtype=src_img.dtype)
    tri = scipy.spatial.Delaunay(dst_pts)
    for simplex in tri.simplices:
        t_src = [src_pts[simplex[0]], src_pts[simplex[1]], src_pts[simplex[2]]]
        t_dst = [dst_pts[simplex[0]], dst_pts[simplex[1]], dst_pts[simplex[2]]]
        warp_triangle(src_img, out_img, t_src, t_dst)
    return out_img


def decontaminate_asset_fringe(asset, is_dark_hair=True):
    """
    Eliminates dark/black halos and white/gray fringe pixels from RGBA assets.
    Propagates pure interior color into semi-transparent border pixels.
    """
    bgr = asset[:, :, :3].copy()
    alpha = asset[:, :, 3].astype(np.float32) / 255.0

    if is_dark_hair:
        core_mask = (alpha > 0.70) & (np.mean(bgr, axis=2) < 130)
    else:
        core_mask = (alpha > 0.70)

    if np.sum(core_mask) == 0:
        core_mask = (alpha > 0.70)

    if is_dark_hair:
        bad_fringe = (alpha > 0.02) & ((alpha < 0.85) | (np.mean(bgr, axis=2) > 115) | (np.mean(bgr, axis=2) < 15))
    else:
        bad_fringe = (alpha > 0.02) & (alpha < 0.85)

    inpaint_mask = bad_fringe.astype(np.uint8) * 255
    if np.sum(core_mask) > 100 and np.sum(inpaint_mask) > 0:
        clean_bgr = cv2.inpaint(bgr, inpaint_mask, 5, cv2.INPAINT_TELEA)
    else:
        clean_bgr = bgr.copy()

    a_norm = np.where(alpha < 0.04, 0.0, alpha)
    a_norm = np.clip((a_norm - 0.04) / 0.96, 0.0, 1.0)
    a_clean = a_norm * a_norm * (3.0 - 2.0 * a_norm)

    return np.dstack([clean_bgr, (a_clean * 255.0).astype(np.uint8)])


# -------------------------------------------------------------------------
# STAGE 4: CLEAN SHAVEN RECONSTRUCTION
# -------------------------------------------------------------------------

def clean_shave_beard_if_needed(canvas, geom, facial_hair, skin_bgr, regions=None):
    """
    Phase 4.3: Clean Shaven Reconstruction.
    When 'Clean Shaven' is selected, detects dense facial hair across chin, jaw, and moustache.
    Uses anatomical region masks (moustache_region, beard_jaw_region, chin) to suppress hair
    and reconstruct smooth skin texture while strictly protecting lip vermilion.
    """
    if facial_hair != 'Clean Shaven':
        return canvas

    h, w = geom['h'], geom['w']
    chin = geom['chin']
    fh, fw = geom['fh'], geom['fw']
    u_par = geom['u_par']
    u_perp = geom['u_perp']
    subnasale = geom['subnasale']

    chin_patch = canvas[int(geom['chin_tip'][1] - 0.22 * fh):int(geom['chin_tip'][1] - 0.04 * fh),
                        max(0, int(geom['chin_tip'][0] - 0.18 * fw)):min(w, int(geom['chin_tip'][0] + 0.18 * fw))]
    if chin_patch.size == 0:
        return canvas

    chin_gray = cv2.cvtColor(chin_patch, cv2.COLOR_BGR2GRAY)
    dark_ratio = np.mean(chin_gray < 50)
    p10 = np.percentile(chin_gray, 10)
    if dark_ratio < 0.15 and p10 > 45:
        # Subject is already clean shaven
        return canvas

    # Target shave region from anatomical masks if available, else polygon
    if regions is not None and 'beard_jaw_region' in regions:
        shave_float = np.clip(regions['beard_jaw_region'] + regions['chin'] + regions['moustache_region'], 0.0, 1.0)
        shave_mask = (shave_float > 0.15).astype(np.uint8) * 255
    else:
        shave_mask = np.zeros((h, w), dtype=np.uint8)
        jaw_pts = chin[0:17]
        neck_pts = []
        for pt in jaw_pts[3:14]:
            neck_pts.append(pt + (0.10 * fh) * u_perp)
        neck_pts = np.array(neck_pts[::-1], dtype=np.float32)
        cheek_L = geom['mouth_L'] + (0.04 * fh) * u_perp - (0.08 * fw) * u_par
        cheek_R = geom['mouth_R'] + (0.04 * fh) * u_perp + (0.08 * fw) * u_par
        philtrum_top = subnasale - (0.04 * fh) * u_perp
        poly = np.vstack([jaw_pts[:2], [cheek_L], [philtrum_top], [cheek_R], jaw_pts[14:], neck_pts])
        cv2.fillPoly(shave_mask, [np.int32(poly)], 255)

    # Protect lips vermilion
    lip_hull = cv2.convexHull(np.int32(geom['lips']))
    lip_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(lip_mask, [lip_hull], 255)
    shave_mask[lip_mask > 0] = 0

    # Sample left and right cheek patches for spatially balanced skin tone
    cheek_L = canvas[int(geom['pupil_L'][1] + 0.15*fh):int(geom['pupil_L'][1] + 0.35*fh),
                     int(geom['pupil_L'][0] - 0.12*fw):int(geom['pupil_L'][0] + 0.12*fw)]
    cheek_R = canvas[int(geom['pupil_R'][1] + 0.15*fh):int(geom['pupil_R'][1] + 0.35*fh),
                     int(geom['pupil_R'][0] - 0.12*fw):int(geom['pupil_R'][0] + 0.12*fw)]

    skin_L = np.median(cheek_L, axis=(0, 1)) if cheek_L.size > 0 else skin_bgr
    skin_R = np.median(cheek_R, axis=(0, 1)) if cheek_R.size > 0 else skin_bgr

    lab_L = cv2.cvtColor(np.uint8([[skin_L]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    lab_R = cv2.cvtColor(np.uint8([[skin_R]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

    # Spatially varying skin tone across face width
    span_x = max(10.0, geom['pupil_R'][0] - geom['pupil_L'][0])
    ref_lab_field = np.zeros((h, w, 3), dtype=np.float32)
    for col_x in range(w):
        wt_R = np.clip((col_x - geom['pupil_L'][0]) / span_x, 0.0, 1.0)
        ref_lab_field[:, col_x, :] = (1.0 - wt_R) * lab_L + wt_R * lab_R

    lab = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB).astype(np.float32)
    bp = (shave_mask > 0)
    dark_hair = bp & (lab[:, :, 0] < ref_lab_field[:, :, 0] * 0.88)

    inpaint_mask = np.zeros((h, w), dtype=np.uint8)
    inpaint_mask[dark_hair] = 255
    clean_bgr = cv2.inpaint(canvas, inpaint_mask, 7, cv2.INPAINT_TELEA)

    clean_lab = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    clean_lab[:, :, 0][bp] = 0.35 * clean_lab[:, :, 0][bp] + 0.65 * ref_lab_field[:, :, 0][bp]
    clean_lab[:, :, 1][bp] = 0.20 * clean_lab[:, :, 1][bp] + 0.80 * ref_lab_field[:, :, 1][bp]
    clean_lab[:, :, 2][bp] = 0.20 * clean_lab[:, :, 2][bp] + 0.80 * ref_lab_field[:, :, 2][bp]

    smoothed_bgr = cv2.cvtColor(np.clip(clean_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    smoothed = cv2.bilateralFilter(smoothed_bgr, 7, 25, 25)

    skin_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    texture_hp = (skin_gray.astype(np.float32) - cv2.GaussianBlur(skin_gray.astype(np.float32), (5, 5), 1.0))
    textured = np.clip(smoothed.astype(np.float32) + texture_hp[:, :, np.newaxis] * 0.25, 0, 255).astype(np.uint8)

    mask_f = cv2.GaussianBlur(shave_mask.astype(np.float32) / 255.0, (15, 15), 5.0)
    mf3 = np.dstack([mask_f] * 3)
    return (textured.astype(np.float32) * mf3 + canvas.astype(np.float32) * (1.0 - mf3)).astype(np.uint8)


# -------------------------------------------------------------------------
# STAGE 5: ORIGINAL HAIR SUPPRESSION
# -------------------------------------------------------------------------

def suppress_original_hair(canvas, geom, hair_style, headwear, bg_bgr, skin_bgr=None, regions=None):
    """
    Phase 4.6: Precise Semantic Hair Suppression.
    Uses authoritative BiSeNet parser hair mask to completely suppress subject's original
    hair into a smooth, gradient-matched background plate.
    - If Keep Original: original hair is 100% preserved.
    - If replacing hairstyle (Short, Long, Straight, Wavy, Curly, Bald):
      1. Obtains precise hair segmentation (regions['hair'] minus face skin/brows/eyes).
      2. Dilates mask by 9px to capture outer strand boundaries and suppress tall pompadours/curls.
      3. Inpaints and blends with clean background plate.
      4. For Bald: also blends cranial dome with skin tone.
      5. Forehead, eyebrows, eyes, and facial skin are strictly protected.
    """
    if hair_style == 'Keep Original':
        return canvas

    if skin_bgr is None:
        skin_bgr = np.array([160.0, 180.0, 205.0], dtype=np.float32)

    h, w = geom['h'], geom['w']
    chin = geom['chin']
    hairline_C = geom['hairline_C']
    fw = geom['fw']
    fh = geom['fh']
    u_par = geom['u_par']
    u_perp = geom['u_perp']

    # Sample true background from outer canvas margins
    col_L = np.median(canvas[:, :15], axis=1).astype(np.float32)
    col_R = np.median(canvas[:, -15:], axis=1).astype(np.float32)
    bg_plate = np.zeros_like(canvas, dtype=np.float32)
    for col_x in range(w):
        wt_R = float(col_x) / float(max(1, w - 1))
        bg_plate[:, col_x] = (1.0 - wt_R) * col_L + wt_R * col_R

    if regions is not None and 'hair' in regions and np.sum(regions['hair'] > 0.20) > 100:
        hair_m = regions['hair'].copy()
        if 'face_skin' in regions:
            hair_m[regions['face_skin'] > 0.30] = 0.0
        if 'left_eyebrow' in regions:
            hair_m[regions['left_eyebrow'] > 0.25] = 0.0
        if 'right_eyebrow' in regions:
            hair_m[regions['right_eyebrow'] > 0.25] = 0.0
        if 'left_eye' in regions:
            hair_m[regions['left_eye'] > 0.25] = 0.0
        if 'right_eye' in regions:
            hair_m[regions['right_eye'] > 0.25] = 0.0

        clean_hair_bin = (hair_m > 0.20).astype(np.uint8)
        if hair_style == 'Bald':
            scalp_skin = np.zeros_like(canvas, dtype=np.float32)
            for r in range(h):
                frac = np.clip((float(r) - (hairline_C[1] - 0.25 * fh)) / (0.35 * fh), 0.70, 1.0)
                scalp_skin[r, :] = skin_bgr * frac
            hair_blur = cv2.GaussianBlur(clean_hair_bin.astype(np.float32), (11, 11), 3.0)[:, :, np.newaxis]
            return (canvas.astype(np.float32) * (1.0 - hair_blur) + scalp_skin * hair_blur).astype(np.uint8)
        dil_hair = cv2.dilate(clean_hair_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        suppress_mask = cv2.GaussianBlur(dil_hair.astype(np.float32), (15, 15), 4.0)[:, :, np.newaxis]
    else:
        # Fallback to cranial landmark geometry
        face_mask = np.zeros((h, w), dtype=np.uint8)
        forehead_curve = []
        for deg in np.linspace(0, 180, 25):
            rad = np.radians(deg)
            px = int(hairline_C[0] + (fw * 0.46) * np.cos(rad) * u_par[0] + (fh * 0.02) * np.sin(rad) * u_perp[0])
            py = int(hairline_C[1] + (fw * 0.46) * np.cos(rad) * u_par[1] + (fh * 0.02) * np.sin(rad) * u_perp[1])
            forehead_curve.append([px, py])
        forehead_curve = np.array(forehead_curve, dtype=np.int32)
        face_poly = np.vstack([chin, forehead_curve]).astype(np.int32)
        cv2.fillPoly(face_mask, [face_poly], 255)

        suppress_m = np.zeros((h, w), dtype=np.float32)
        top_poly = np.array([
            [0, 0], [w, 0],
            [w, int(geom['temple_R'][1] + 0.12 * fh)],
            [int(geom['temple_R'][0] + 0.25 * fw), int(geom['temple_R'][1] + 0.12 * fh)],
            [int(hairline_C[0] + 0.46 * fw * u_par[0]), int(hairline_C[1] + 0.46 * fw * u_par[1])],
            [int(hairline_C[0] - 0.46 * fw * u_par[0]), int(hairline_C[1] - 0.46 * fw * u_par[1])],
            [int(geom['temple_L'][0] - 0.25 * fw), int(geom['temple_L'][1] + 0.12 * fh)],
            [0, int(geom['temple_L'][1] + 0.12 * fh)]
        ], dtype=np.int32)
        cv2.fillPoly(suppress_m, [top_poly], 1.0)
        suppress_m[face_mask > 0] = 0.0
        suppress_mask = cv2.GaussianBlur(suppress_m, (15, 15), 5.0)[:, :, np.newaxis]

    return (canvas.astype(np.float32) * (1.0 - suppress_mask) + bg_plate * suppress_mask).astype(np.uint8)


# -------------------------------------------------------------------------
# STAGE 6: SCALP & BALD CRANIAL VAULT RECONSTRUCTION
# -------------------------------------------------------------------------

def render_bald_appearance(canvas, geom, skin_bgr, bg_bgr):
    """
    Phase 4.2.2: Renders realistic bald appearance:
      1. Dense contour mapping of photographic cranial scalp asset.
      2. Natural cranial vault geometry oriented to subject's head roll angle theta.
      3. LAB color and luminance adaptation matching subject's exact forehead skin tone.
      4. Seamless exponential blend into upper forehead at mid-brow.
      5. Elimination of residual hair fragments and artificial dome boundaries.
    """
    bald_path = get_asset_path('bald.png')
    if not os.path.exists(bald_path):
        return canvas

    bald_asset = cv2.imread(bald_path, cv2.IMREAD_UNCHANGED)
    if bald_asset is None:
        return canvas

    h, w = geom['h'], geom['w']
    fw = geom['fw']
    fh = geom['fh']
    u_par = geom['u_par']
    u_perp = geom['u_perp']
    hairline_C = geom['hairline_C']
    apex = geom['apex']
    mid_brow = geom['mid_brow']

    b_bgr = bald_asset[:, :, :3]
    b_alpha = bald_asset[:, :, 3].astype(np.float32) / 255.0
    b_lab = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    skin_lab = cv2.cvtColor(np.uint8([[skin_bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

    # Color match in LAB space
    core = b_alpha > 0.3
    cur_L = np.median(b_lab[:, :, 0][core])
    cur_A = np.median(b_lab[:, :, 1][core])
    cur_B = np.median(b_lab[:, :, 2][core])

    b_lab[:, :, 0] = np.clip(b_lab[:, :, 0] * (skin_lab[0] / max(1.0, cur_L)), 10.0, 240.0)
    b_lab[:, :, 1] = np.clip(b_lab[:, :, 1] + (skin_lab[1] - cur_A), 0, 255)
    b_lab[:, :, 2] = np.clip(b_lab[:, :, 2] + (skin_lab[2] - cur_B), 0, 255)
    matched_bgr = cv2.cvtColor(b_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    matched_asset = np.dstack([matched_bgr, bald_asset[:, :, 3]])

    # Dense contour sampling along perimeter of bald asset (avoids chord clipping)
    cnts, _ = cv2.findContours((bald_asset[:, :, 3] > 20).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return canvas
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    indices = np.linspace(0, len(c) - 1, 48, dtype=int)
    src_contour = c[indices].astype(np.float32)

    src_cx, src_cy = 512.0, 530.0
    dst_cx = hairline_C[0] - 0.06 * fh * u_perp[0]
    dst_cy = hairline_C[1] - 0.06 * fh * u_perp[1]
    target_rx = fw * 0.54
    target_ry = fh * 0.46

    dst_contour = []
    for pt in src_contour:
        adx = (pt[0] - src_cx) / 415.0
        ady = (pt[1] - src_cy) / 415.0
        dst_x = dst_cx + (adx * target_rx) * u_par[0] + (ady * target_ry) * u_perp[0]
        dst_y = dst_cy + (adx * target_rx) * u_par[1] + (ady * target_ry) * u_perp[1]
        dst_contour.append([dst_x, dst_y])
    dst_contour = np.array(dst_contour, dtype=np.float32)

    # Interior anchors
    src_interior = np.array([[512, 530], [512, 250], [512, 800], [300, 530], [724, 530]], dtype=np.float32)
    dst_interior = np.array([
        [dst_cx, dst_cy],
        [dst_cx - 0.28 * target_ry * u_perp[0], dst_cy - 0.28 * target_ry * u_perp[1]],
        mid_brow - 0.02 * fh * u_perp,
        [dst_cx - 0.50 * target_rx * u_par[0], dst_cy - 0.50 * target_rx * u_par[1]],
        [dst_cx + 0.50 * target_rx * u_par[0], dst_cy + 0.50 * target_rx * u_par[1]]
    ], dtype=np.float32)

    # Outer envelope corners
    src_env = np.array([[0, 0], [1024, 0], [0, 1024], [1024, 1024]], dtype=np.float32)
    dst_env = np.array([
        apex - 0.40 * fh * u_perp - 0.90 * fw * u_par,
        apex - 0.40 * fh * u_perp + 0.90 * fw * u_par,
        mid_brow + 0.40 * fh * u_perp - 0.90 * fw * u_par,
        mid_brow + 0.40 * fh * u_perp + 0.90 * fw * u_par
    ], dtype=np.float32)

    src_pts = np.vstack([src_contour, src_interior, src_env])
    dst_pts = np.vstack([dst_contour, dst_interior, dst_env])

    warped = piecewise_affine_warp(matched_asset, src_pts, dst_pts, (h, w, 4))
    w_bgr = warped[:, :, :3]
    w_alpha = warped[:, :, 3].astype(np.float32) / 255.0

    # Seamless linear fade into upper forehead between hairline and mid-brow
    mb_y = int(mid_brow[1])
    hl_y = int(hairline_C[1])
    fade_top = hl_y - int(0.02 * fh)
    fade_bot = mb_y - int(0.01 * fh)
    for r in range(max(0, fade_top), min(h, fade_bot)):
        factor = 1.0 - float(r - fade_top) / float(max(1, fade_bot - fade_top))
        w_alpha[r, :] *= factor
    w_alpha[fade_bot:, :] = 0.0

    w_alpha = cv2.GaussianBlur(w_alpha, (5, 5), 1.2)[:, :, np.newaxis]

    # Harmonize with subject skin pore grain
    skin_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
    texture_hp = (skin_gray - cv2.GaussianBlur(skin_gray, (5, 5), 1.0))[:, :, np.newaxis]
    textured_bgr = np.clip(w_bgr.astype(np.float32) + texture_hp * 0.20, 0, 255)

    return (textured_bgr * w_alpha + canvas.astype(np.float32) * (1.0 - w_alpha)).astype(np.uint8)


def _tint_hair_bgr(bgr_img, mask_01, hair_color):
    """Tints segmented hair pixels in LAB+HSV while preserving natural highlights/texture."""
    if not hair_color:
        return bgr_img
    hc = str(hair_color).strip().lower()
    if hc in ('', 'keep original', 'none'):
        return bgr_img

    palette = {
        'jet black': {'L_mul': 0.52, 'a': 128.0, 'b': 128.0, 'sat_mul': 0.25},
        'black': {'L_mul': 0.58, 'a': 128.0, 'b': 128.0, 'sat_mul': 0.30},
        'dark brown': {'L_mul': 0.72, 'a': 134.0, 'b': 138.0, 'sat_mul': 0.75},
        'light brown': {'L_mul': 1.12, 'a': 136.0, 'b': 148.0, 'sat_mul': 0.85},
        'auburn / red': {'L_mul': 0.96, 'a': 148.0, 'b': 146.0, 'sat_mul': 1.05},
        'blonde': {'L_mul': 1.52, 'a': 130.0, 'b': 158.0, 'sat_mul': 0.85},
        'grey / white': {'L_mul': 1.65, 'a': 128.0, 'b': 126.0, 'sat_mul': 0.08},
        'salt & pepper': {'L_mul': 1.24, 'a': 128.0, 'b': 126.0, 'sat_mul': 0.16},
    }
    spec = palette.get(hc)
    if not spec:
        return bgr_img

    h, w = bgr_img.shape[:2]
    m = np.clip(mask_01.astype(np.float32), 0.0, 1.0)
    if m.ndim == 2:
        m = m[:, :, np.newaxis]

    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    new_L = np.clip(L * spec['L_mul'] + (25.0 if spec['L_mul'] > 1.3 else 0.0), 10.0, 242.0)

    if hc == 'salt & pepper':
        rng = np.random.default_rng(42)
        silver_strand = cv2.GaussianBlur(rng.uniform(0.0, 1.0, (h, w)).astype(np.float32), (3, 7), 1.0)
        strand_mask = (silver_strand > 0.56).astype(np.float32)
        new_L = np.clip(L * 0.72 * (1.0 - strand_mask) + np.clip(L * 1.75 + 40.0, 0, 245) * strand_mask, 12.0, 245.0)

    out_lab = lab.copy()
    out_lab[:, :, 0] = new_L
    out_lab[:, :, 1] = lab[:, :, 1] * (1.0 - 0.75 * spec['sat_mul']) + spec['a'] * (0.75 * spec['sat_mul']) if spec['sat_mul'] > 0.2 else spec['a']
    out_lab[:, :, 2] = lab[:, :, 2] * (1.0 - 0.75 * spec['sat_mul']) + spec['b'] * (0.75 * spec['sat_mul']) if spec['sat_mul'] > 0.2 else spec['b']

    tinted_bgr = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    return np.clip(tinted_bgr * m + bgr_img.astype(np.float32) * (1.0 - m), 0, 255).astype(np.uint8)


# -------------------------------------------------------------------------
# STAGE 7: GEOMETRY-AWARE HAIRSTYLE WARPING
# -------------------------------------------------------------------------

def render_selected_hairstyle(canvas, geom, hair_style, is_cap_worn=False, hair_color='Keep Original', hair_length='Keep Original', hair_texture='Keep Original'):
    """
    Phase 4.6: Photographic Hairstyle Synthesis with Anatomical Alignment + Optional Hair Dye Grading.
    Features:
      - High-resolution photographic assets from static/variation_assets_photo/
      - Person-specific 2D affine warping conforming to head roll angle theta
      - Independent width (sx) and height (sy) scaling matching skull dimensions
      - Anatomical anchoring to Trichion hairline center (and nasion for Curly bangs)
      - Individual ocular, nasal, oral, and brow protection (no cheek cutting)
      - Micro-follicle grain at hairline forehead transition zone
      - Local LAB color & ambient lighting harmonization (source face untouched)
      - Cap occlusion: neatly layers under cap crown when headwear is selected
    """
    if hair_style in ['Keep Original', 'Bald']:
        return canvas

    fname_map = {
        'Short': 'short_hair.png',
        'Long': 'long_hair.png',
        'Straight': 'straight_hair.png',
        'Wavy': 'wavy_hair.png',
        'Curly': 'curly_hair.png'
    }
    asset_file = fname_map.get(hair_style)
    if not asset_file:
        return canvas

    asset_path = get_asset_path(asset_file)
    if not os.path.exists(asset_path):
        return canvas

    asset = cv2.imread(asset_path, cv2.IMREAD_UNCHANGED)
    if asset is None:
        return canvas

    asset_clean = decontaminate_asset_fringe(asset, is_dark_hair=True)

    h, w = geom['h'], geom['w']
    fw = geom['fw']
    fh = geom['fh']
    angle = geom['angle']
    u_par = geom['u_par']
    u_perp = geom['u_perp']
    hairline_C = geom['hairline_C']
    chin_tip = geom['chin_tip']

    DONORS = {
        'Short': {'anchor': (512.0, 210.0), 'fw': 340.0, 'fh': 300.0, 'hairline_off': 0.0},
        'Curly': {'anchor': (512.0, 385.0), 'fw': 380.0, 'fh': 320.0, 'hairline_off': 0.12},
        'Long': {'anchor': (512.0, 135.0), 'fw': 270.0, 'fh': 290.0, 'hairline_off': -0.02},
        'Straight': {'anchor': (512.0, 175.0), 'fw': 330.0, 'fh': 310.0, 'hairline_off': -0.01},
        'Wavy': {'anchor': (512.0, 160.0), 'fw': 290.0, 'fh': 300.0, 'hairline_off': -0.02}
    }
    d = DONORS.get(hair_style, DONORS['Short'])

    # Independent scale factors matching skull proportions + hair_length scaling
    len_low = str(hair_length or '').strip().lower()
    sy_len_mult = 1.0
    if 'very short' in len_low or 'buzz' in len_low:
        sy_len_mult = 0.86
    elif len_low == 'short':
        sy_len_mult = 0.94
    elif 'medium' in len_low or 'shoulder' in len_low:
        sy_len_mult = 1.06
    elif len_low == 'long':
        sy_len_mult = 1.16

    sx = (fw / d['fw']) * (0.95 if hair_style == 'Short' else 1.0)
    sy = (fh / d['fh']) * (0.95 if hair_style == 'Short' else 1.0) * sy_len_mult

    # Anatomical target anchor
    if hair_style == 'Curly':
        target_anchor = geom['nasion'] - 0.12 * fh * u_perp
    else:
        target_anchor = hairline_C + d['hairline_off'] * fh * u_perp

    dx, dy = d['anchor']
    tx, ty = target_anchor

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    M = np.zeros((2, 3), dtype=np.float32)
    M[0, 0] = cos_a * sx
    M[0, 1] = -sin_a * sy
    M[0, 2] = tx - (dx * M[0, 0] + dy * M[0, 1])

    M[1, 0] = sin_a * sx
    M[1, 1] = cos_a * sy
    M[1, 2] = ty - (dx * M[1, 0] + dy * M[1, 1])

    warped = cv2.warpAffine(asset_clean, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    w_bgr = warped[:, :, :3]
    w_alpha = warped[:, :, 3].astype(np.float32) / 255.0

    # If cap is worn, occlude upper scalp hair under cap crown
    if is_cap_worn:
        cap_visor_y = int(hairline_C[1] + 0.02 * fh * u_perp[1])
        x_min_cap = max(0, int(hairline_C[0] - 0.35 * fw))
        x_max_cap = min(w, int(hairline_C[0] + 0.35 * fw))
        for r in range(0, min(h, cap_visor_y)):
            w_alpha[r, x_min_cap:x_max_cap] *= 0.08

    # Feature protection: protect left_eye, right_eye, nose_tip, lips, brows INDIVIDUALLY
    # (Never form a single convex hull connecting eyes to mouth across cheeks)
    feature_mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(feature_mask, [cv2.convexHull(np.int32(geom['l_eye']))], 1.0)
    cv2.fillPoly(feature_mask, [cv2.convexHull(np.int32(geom['r_eye']))], 1.0)
    cv2.fillPoly(feature_mask, [cv2.convexHull(np.int32(geom['nose_tip']))], 1.0)
    cv2.fillPoly(feature_mask, [cv2.convexHull(np.int32(geom['lips']))], 1.0)
    cv2.fillPoly(feature_mask, [cv2.convexHull(np.int32(geom['brows']))], 1.0)
    feature_mask = cv2.dilate(feature_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    feature_mask = cv2.GaussianBlur(feature_mask, (7, 7), 1.5)
    clean_alpha = w_alpha * (1.0 - feature_mask)

    # Hairline Forehead Transition Zone: micro-follicle grain
    hl_y = int(target_anchor[1])
    band_top = max(0, int(hl_y - 0.05 * fh))
    band_bot = min(h, int(hl_y + 0.03 * fh))
    if band_bot > band_top:
        np.random.seed(42)
        grain = np.random.normal(1.0, 0.10, (band_bot - band_top, w)).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (5, 5), 1.2)
        clean_alpha[band_top:band_bot, :] = np.clip(clean_alpha[band_top:band_bot, :] * grain, 0.0, 1.0)

    # Local LAB color & lighting harmonization (local adjustment on hair asset only)
    w_lab = cv2.cvtColor(w_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    skin_lab = cv2.cvtColor(np.uint8([[geom['skin_bgr']]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    bg_lab = cv2.cvtColor(np.uint8([[geom['bg_bgr']]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    ambient_A = 0.55 * skin_lab[1] + 0.45 * bg_lab[1]
    ambient_B = 0.55 * skin_lab[2] + 0.45 * bg_lab[2]
    w_lab[:, :, 1] = np.clip(w_lab[:, :, 1] + (ambient_A - 128.0) * 0.16, 0, 255)
    w_lab[:, :, 2] = np.clip(w_lab[:, :, 2] + (ambient_B - 128.0) * 0.16, 0, 255)
    harmonized_bgr = cv2.cvtColor(np.clip(w_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if hair_color and str(hair_color).lower() not in ('keep original', 'none', ''):
        harmonized_bgr = _tint_hair_bgr(harmonized_bgr, (clean_alpha > 0.15).astype(np.float32), hair_color)

    ca3 = np.dstack([clean_alpha] * 3)
    return (harmonized_bgr.astype(np.float32) * ca3 + canvas.astype(np.float32) * (1.0 - ca3)).astype(np.uint8)


# -------------------------------------------------------------------------
# STAGE 8: FACIAL HAIR
# -------------------------------------------------------------------------

def render_selected_facial_hair(canvas, geom, facial_hair, regions=None):
    """
    Phase 4.6: Anatomically Aligned Facial Hair Synthesis.
      Clean Shaven: Handled in Stage 4
      Light / Heavy Stubble: Directional follicle grain along jawline & chin (preserved as visually acceptable)
      Moustache: Philtrum-aligned, upper lip curvature conforming, vermilion-protected
      Full Beard: Mandibular jaw contour conforming, mouth centered, sideburns tapered into ears
      Beard + Moustache: Harmonized combination
    """
    if facial_hair in ['Keep Original', 'Clean Shaven']:
        return canvas

    h, w = geom['h'], geom['w']
    chin = geom['chin']
    fh, fw = geom['fh'], geom['fw']
    u_par = geom['u_par']
    u_perp = geom['u_perp']
    skin_bgr = geom['skin_bgr']

    if facial_hair in ['Light Stubble', 'Heavy Stubble']:
        stubble_mask = np.zeros((h, w), dtype=np.float32)
        beard_pts = chin[2:15]
        top_y = geom['subnasale'] + (0.04 * fh) * u_perp
        poly = np.vstack([beard_pts, [top_y + (0.20 * fw) * u_par, top_y - (0.20 * fw) * u_par]])
        cv2.fillPoly(stubble_mask, [np.int32(poly)], 1.0)

        lip_hull = cv2.convexHull(np.int32(geom['lips']))
        cv2.fillPoly(stubble_mask, [lip_hull], 0.0)
        stubble_mask = cv2.GaussianBlur(stubble_mask, (15, 15), 4.5)[:, :, np.newaxis]

        np.random.seed(42)
        noise = np.random.normal(0, 10.0, (h, w, 1)).astype(np.float32)
        alpha_val = 0.35 if facial_hair == 'Light Stubble' else 0.55
        darkened = np.clip(canvas.astype(np.float32) * (0.80 if facial_hair == 'Light Stubble' else 0.65) + noise, 10.0, 240.0)
        canvas = (canvas.astype(np.float32) * (1.0 - stubble_mask * alpha_val) + darkened * (stubble_mask * alpha_val)).astype(np.uint8)

    if facial_hair in ['Moustache', 'Beard + Moustache']:
        m_asset = cv2.imread(get_asset_path('moustache.png'), cv2.IMREAD_UNCHANGED)
        if m_asset is not None:
            m_clean = decontaminate_asset_fringe(m_asset, is_dark_hair=True)
            mouth_c = (geom['top_lip'][3] + geom['bottom_lip'][3]) / 2.0
            subnasale = geom['subnasale']

            target_w = int(fw * 0.58)
            scale = target_w / float(m_clean.shape[1])
            target_h = int(m_clean.shape[0] * scale)

            resized = cv2.resize(m_clean, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            rot_mat = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), -np.degrees(geom['angle']), 1.0)
            rotated = cv2.warpAffine(resized, rot_mat, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

            anchor_x = int(subnasale[0] - target_w / 2.0)
            anchor_y = int(subnasale[1] + 0.01 * fh - 310 * scale)

            bx1 = max(0, anchor_x)
            by1 = max(0, anchor_y)
            bx2 = min(w, anchor_x + target_w)
            by2 = min(h, anchor_y + target_h)

            ax1 = bx1 - anchor_x
            ay1 = by1 - anchor_y
            ax2 = ax1 + (bx2 - bx1)
            ay2 = ay1 + (by2 - by1)

            if bx2 > bx1 and by2 > by1:
                crop_m = rotated[ay1:ay2, ax1:ax2]
                m_bgr = crop_m[:, :, :3].astype(np.float32)
                m_alpha = (crop_m[:, :, 3].astype(np.float32) / 255.0)

                # Density gradient: thicker at philtrum, softer at corners
                philtrum_x = geom['philtrum'][0]
                for c in range(bx1, bx2):
                    dx = abs(c - philtrum_x) / (0.40 * fw)
                    falloff = np.clip(1.0 - 0.30 * (dx ** 1.5), 0.50, 1.0)
                    m_alpha[:, c - bx1] *= falloff

                # Protect top lip vermilion
                lip_hull = cv2.convexHull(np.int32(geom['top_lip']))
                lip_mask = np.zeros((h, w), dtype=np.float32)
                cv2.fillPoly(lip_mask, [lip_hull], 1.0)
                if regions is not None and 'mouth_lips' in regions:
                    lip_mask = np.maximum(lip_mask, regions['mouth_lips'])
                lip_mask = cv2.GaussianBlur(lip_mask, (7, 7), 2.0)
                m_alpha *= (1.0 - lip_mask[by1:by2, bx1:bx2])

                # Dark fringe tinting to eliminate white halo
                fringe = (m_alpha > 0.02) & (m_alpha < 0.90)
                dark_tone = np.array([25.0, 22.0, 20.0], dtype=np.float32)
                m_bgr[fringe] = m_bgr[fringe] * m_alpha[fringe, np.newaxis] + dark_tone * (1.0 - m_alpha[fringe, np.newaxis])

                ma3 = np.dstack([m_alpha] * 3)
                canvas[by1:by2, bx1:bx2] = (m_bgr * ma3 + canvas[by1:by2, bx1:bx2].astype(np.float32) * (1.0 - ma3)).astype(np.uint8)

    if facial_hair in ['Full Beard', 'Beard + Moustache']:
        chin_patch = canvas[int(geom['chin_tip'][1] - 0.22 * fh):int(geom['chin_tip'][1] - 0.04 * fh),
                            max(0, int(geom['chin_tip'][0] - 0.18 * fw)):min(w, int(geom['chin_tip'][0] + 0.18 * fw))]
        chin_gray = cv2.cvtColor(chin_patch, cv2.COLOR_BGR2GRAY) if chin_patch.size > 0 else np.array([120])
        already_bearded = (np.mean(chin_gray < 50) > 0.15 and np.percentile(chin_gray, 10) < 45)

        if not already_bearded:
            b_asset = cv2.imread(get_asset_path('full_beard.png'), cv2.IMREAD_UNCHANGED)
            if b_asset is not None:
                b_clean = decontaminate_asset_fringe(b_asset, is_dark_hair=True)
                mouth_c = (geom['top_lip'][3] + geom['bottom_lip'][3]) / 2.0
                ear_L = geom['ear_L']
                ear_R = geom['ear_R']

                target_w = int(fw * 1.15)
                scale = target_w / 810.0
                target_h = int(1024 * scale)

                resized = cv2.resize(b_clean, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                rot_mat = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), -np.degrees(geom['angle']), 1.0)
                rotated = cv2.warpAffine(resized, rot_mat, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

                anchor_x = int(mouth_c[0] - target_w / 2.0)
                anchor_y = int(mouth_c[1] - 400 * scale)

                bx1 = max(0, anchor_x)
                by1 = max(0, anchor_y)
                bx2 = min(w, anchor_x + target_w)
                by2 = min(h, anchor_y + target_h)

                ax1 = bx1 - anchor_x
                ay1 = by1 - anchor_y
                ax2 = ax1 + (bx2 - bx1)
                ay2 = ay1 + (by2 - by1)

                if bx2 > bx1 and by2 > by1:
                    crop_b = rotated[ay1:ay2, ax1:ax2]
                    b_bgr = crop_b[:, :, :3].astype(np.float32)
                    b_alpha = (crop_b[:, :, 3].astype(np.float32) / 255.0)

                    # Eliminate halos on fringe pixels:
                    fringe = (b_alpha > 0.02) & (b_alpha < 0.92)
                    dark_tone = np.array([25.0, 22.0, 20.0], dtype=np.float32)
                    b_bgr[fringe] = b_bgr[fringe] * b_alpha[fringe, np.newaxis] + dark_tone * (1.0 - b_alpha[fringe, np.newaxis])

                    # Taper sideburns softly into ears
                    ear_y_local = int((ear_L[1] + ear_R[1]) / 2.0 - by1)
                    if 0 < ear_y_local < b_alpha.shape[0]:
                        for r in range(0, min(ear_y_local, b_alpha.shape[0])):
                            factor = float(r) / float(ear_y_local)
                            b_alpha[r, :] *= (factor ** 1.5)

                    # Feather upper cheek border into skin
                    subnasale_y_local = int(geom['subnasale'][1] - by1)
                    if 0 < subnasale_y_local < b_alpha.shape[0]:
                        for r in range(0, min(subnasale_y_local, b_alpha.shape[0])):
                            b_alpha[r, :] *= min(1.0, float(r) / float(max(1, subnasale_y_local)))

                    # Protect lips & mouth cavity
                    lip_hull = cv2.convexHull(np.int32(geom['lips']))
                    lip_mask = np.zeros((h, w), dtype=np.float32)
                    cv2.fillPoly(lip_mask, [lip_hull], 1.0)
                    if regions is not None and 'mouth_lips' in regions:
                        lip_mask = np.maximum(lip_mask, regions['mouth_lips'])
                    lip_mask = cv2.GaussianBlur(lip_mask, (7, 7), 2.0)
                    b_alpha *= (1.0 - lip_mask[by1:by2, bx1:bx2])

                    # Adaptive luminance matching natural eyebrow tone
                    brow_pts = geom['brows'].astype(int)
                    brow_patch = canvas[np.min(brow_pts[:, 1]):np.max(brow_pts[:, 1])+1, np.min(brow_pts[:, 0]):np.max(brow_pts[:, 0])+1]
                    brow_gray = cv2.cvtColor(brow_patch, cv2.COLOR_BGR2GRAY) if brow_patch.size > 0 else np.array([45])
                    brow_lum = float(np.percentile(brow_gray, 20))
                    lum_factor = np.clip(brow_lum / 65.0, 0.50, 1.30)
                    b_bgr = np.clip(b_bgr * lum_factor, 0, 255)

                    ba3 = np.dstack([b_alpha] * 3)
                    canvas[by1:by2, bx1:bx2] = (b_bgr * ba3 + canvas[by1:by2, bx1:bx2].astype(np.float32) * (1.0 - ba3)).astype(np.uint8)

    return canvas


# -------------------------------------------------------------------------
# STAGE 9: HEADWEAR
# -------------------------------------------------------------------------

def render_selected_headwear(canvas, geom, headwear, regions=None):
    """
    Phase 4.3: Anatomically Positioned Headwear Synthesis.
      Cap: Sits strictly on cranial vault above brows, with forward visor pitch,
           eyebrow & ocular protection, and subtle forehead contact shadow.
      Turban: Wraps organically around cranial vault, parietal bulges, and temporal contour,
              conforming to head roll without obscuring eyes, eyebrows, nose, or lips.
    """
    if headwear in ['None', None]:
        return canvas

    h, w = geom['h'], geom['w']
    fw = geom['fw']
    fh = geom['fh']
    u_par = geom['u_par']
    u_perp = geom['u_perp']
    hairline_C = geom['hairline_C']
    apex = geom['apex']
    temple_L = geom['temple_L']
    temple_R = geom['temple_R']
    mid_brow = geom['mid_brow']

    angle = np.degrees(geom['angle'])
    if headwear == 'Cap':
        cap_asset = cv2.imread(get_asset_path('cap.png'), cv2.IMREAD_UNCHANGED)
        if cap_asset is not None:
            cap_clean = decontaminate_asset_fringe(cap_asset, is_dark_hair=False)
            th, tw = cap_clean.shape[:2]

            target_w = int(fw * 1.48)
            scale = target_w / float(tw)
            target_h = int(th * scale)

            resized = cv2.resize(cap_clean, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            M = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), -angle, 1.0)
            rot = cv2.warpAffine(resized, M, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

            center_x = int((temple_L[0] + temple_R[0]) / 2.0)
            pos_y = int(mid_brow[1] - 0.05 * fh - target_h * 0.83)
            pos_x = int(center_x - target_w / 2.0)

            # Subtle contact shadow under visor on upper forehead
            shadow_mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(shadow_mask, (center_x, int(mid_brow[1] - 0.04 * fh)),
                        (int(fw * 0.40), int(fh * 0.020)), int(angle), 0, 180, 0.15, -1)
            shadow_mask = cv2.GaussianBlur(shadow_mask, (9, 9), 2.5)
            comp_canvas = canvas.copy().astype(np.float32) * (1.0 - shadow_mask[:, :, np.newaxis])

            # Eyebrow / eye protection
            brow_eye_pts = np.vstack([geom['brows'], geom['eyes']])
            hull = cv2.convexHull(np.int32(brow_eye_pts))
            prot_mask = np.zeros((h, w), dtype=np.float32)
            cv2.fillPoly(prot_mask, [hull], 1.0)
            prot_mask = cv2.GaussianBlur(prot_mask, (11, 11), 3.0)

            for r in range(target_h):
                cy = pos_y + r
                if 0 <= cy < h:
                    for c in range(target_w):
                        cx = pos_x + c
                        if 0 <= cx < w:
                            alpha = (rot[r, c, 3] / 255.0) * (1.0 - prot_mask[cy, cx])
                            if alpha > 0.01:
                                comp_canvas[cy, cx] = rot[r, c, :3] * alpha + comp_canvas[cy, cx] * (1.0 - alpha)

            canvas = np.clip(comp_canvas, 0, 255).astype(np.uint8)

    elif headwear == 'Turban':
        turb_asset = cv2.imread(get_asset_path('turban.png'), cv2.IMREAD_UNCHANGED)
        if turb_asset is not None:
            turb_clean = decontaminate_asset_fringe(turb_asset, is_dark_hair=False)
            th, tw = turb_clean.shape[:2]

            target_w = int(fw * 1.55)
            scale = target_w / float(tw)
            target_h = int(th * scale)

            resized = cv2.resize(turb_clean, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            M = cv2.getRotationMatrix2D((target_w / 2.0, target_h / 2.0), -angle, 1.0)
            rot = cv2.warpAffine(resized, M, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

            center_x = int((temple_L[0] + temple_R[0]) / 2.0)
            pos_y = int(hairline_C[1] + 0.03 * fh - 555.0 * scale)
            pos_x = int(center_x - target_w / 2.0)

            # Subtle contact shadow under turban band on upper forehead
            shadow_mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(shadow_mask, (center_x, int(hairline_C[1] + 0.04 * fh)),
                        (int(fw * 0.44), int(fh * 0.020)), int(angle), 0, 180, 0.15, -1)
            shadow_mask = cv2.GaussianBlur(shadow_mask, (9, 9), 2.5)
            comp_canvas = canvas.copy().astype(np.float32) * (1.0 - shadow_mask[:, :, np.newaxis])

            # Eyebrow / eye protection
            brow_eye_pts = np.vstack([geom['brows'], geom['eyes']])
            hull = cv2.convexHull(np.int32(brow_eye_pts))
            prot_mask = np.zeros((h, w), dtype=np.float32)
            cv2.fillPoly(prot_mask, [hull], 1.0)
            prot_mask = cv2.GaussianBlur(prot_mask, (5, 5), 1.5)

            for r in range(target_h):
                cy = pos_y + r
                if 0 <= cy < h:
                    for c in range(target_w):
                        cx = pos_x + c
                        if 0 <= cx < w:
                            alpha = (rot[r, c, 3] / 255.0) * (1.0 - prot_mask[cy, cx])
                            if alpha > 0.01:
                                comp_canvas[cy, cx] = rot[r, c, :3] * alpha + comp_canvas[cy, cx] * (1.0 - alpha)

            canvas = np.clip(comp_canvas, 0, 255).astype(np.uint8)

    return canvas


# -------------------------------------------------------------------------
# STAGE 9.5: EYEWEAR / SPECTACLES SYNTHESIS
# -------------------------------------------------------------------------

def render_selected_glasses(canvas, geom, glasses_option):
    """
    Renders realistic, anatomically anchored spectacles on facial landmarks.
    Supports Wireframe, Dark Acetate, and Tinted Sunglasses modes.
    """
    g_low = str(glasses_option or '').strip().lower()
    if not g_low or g_low in ('without_glasses', 'without glasses', 'keep original', 'none', 'false', 'no'):
        return canvas

    out = canvas.copy()
    h, w = geom['h'], geom['w']
    fw = geom['fw']
    fh = geom['fh']
    angle = np.degrees(geom['angle'])
    u_par = geom['u_par']
    u_perp = geom['u_perp']

    pupil_L = geom['pupil_L']
    pupil_R = geom['pupil_R']
    nasion = geom['nasion']
    temple_L = geom['temple_L']
    temple_R = geom['temple_R']

    is_wireframe = ('wire' in g_low or 'thin' in g_low)
    is_sunglass = ('sunglass' in g_low or 'tint' in g_low)

    rim_w = int(0.165 * fw)
    rim_h = int(0.125 * fh)
    thickness = max(1, int(fw * (0.006 if is_wireframe else 0.013)))

    frame_color = (110, 116, 124) if is_wireframe else ((18, 18, 22) if is_sunglass else (32, 34, 38))
    frame_bevel = (185, 192, 200) if is_wireframe else (75, 80, 88)

    # 1. Subtle drop shadow layer on face
    shadow_layer = np.zeros((h, w), dtype=np.float32)
    shadow_offset = 0.02 * fh * u_perp
    for p in [pupil_L, pupil_R]:
        sp = p + shadow_offset
        cv2.ellipse(shadow_layer, (int(sp[0]), int(sp[1])), (rim_w + thickness, rim_h + thickness),
                    int(angle), 0, 360, 0.25, -1)
    shadow_layer = cv2.GaussianBlur(shadow_layer, (15, 15), 4.0)
    out = (out.astype(np.float32) * (1.0 - shadow_layer[:, :, np.newaxis] * 0.35)).clip(0, 255).astype(np.uint8)

    # 2. Lens tint (for sunglasses) + anti-reflective lens sheen
    lens_layer = out.copy()
    for p in [pupil_L, pupil_R]:
        lens_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(lens_mask, (int(p[0]), int(p[1])), (rim_w - thickness, rim_h - thickness),
                    int(angle), 0, 360, 255, -1)
        if is_sunglass:
            lm_f = cv2.GaussianBlur(lens_mask.astype(np.float32) / 255.0, (5, 5), 1.0)[:, :, np.newaxis]
            tint_bgr = np.array([32.0, 28.0, 24.0], dtype=np.float32)
            lens_layer = np.clip(lens_layer.astype(np.float32) * (1.0 - lm_f * 0.68) + tint_bgr * (lm_f * 0.68), 0, 255).astype(np.uint8)

        glare = np.zeros((h, w), dtype=np.uint8)
        g_center = p - 0.04 * fh * u_perp - 0.03 * fw * u_par
        g_pts = np.array([
            g_center - 0.08 * fw * u_par - 0.06 * fh * u_perp,
            g_center + 0.02 * fw * u_par - 0.06 * fh * u_perp,
            g_center + 0.08 * fw * u_par + 0.06 * fh * u_perp,
            g_center - 0.02 * fw * u_par + 0.06 * fh * u_perp
        ], dtype=np.int32)
        cv2.fillPoly(glare, [g_pts], 255)
        glare = cv2.bitwise_and(glare, lens_mask)
        glare_blur = cv2.GaussianBlur(glare, (9, 9), 2.0)
        lens_layer = np.where(glare_blur[:, :, np.newaxis] > 0,
                              np.clip(lens_layer.astype(np.float32) + 38.0 * (glare_blur[:, :, np.newaxis] / 255.0), 0, 255).astype(np.uint8),
                              lens_layer)
    out = lens_layer

    # 3. Outer Rims with anti-aliasing
    for p in [pupil_L, pupil_R]:
        center = (int(p[0]), int(p[1]))
        cv2.ellipse(out, center, (rim_w, rim_h), int(angle), 0, 360, frame_color, thickness, cv2.LINE_AA)
        cv2.ellipse(out, center, (rim_w, rim_h), int(angle), 180, 360, frame_bevel, max(1, thickness // 2), cv2.LINE_AA)

    # 4. Bridge across nasion
    bridge_center = nasion + 0.01 * fh * u_perp
    inner_L = pupil_L + (rim_w - 2) * u_par
    inner_R = pupil_R - (rim_w - 2) * u_par
    bridge_pts = np.array([
        inner_L,
        bridge_center - 0.015 * fh * u_perp,
        inner_R
    ], dtype=np.int32)
    cv2.polylines(out, [bridge_pts], False, frame_color, max(2, thickness), cv2.LINE_AA)
    cv2.polylines(out, [bridge_pts - np.array([0, 1], dtype=np.int32)], False, frame_bevel, max(1, thickness // 2), cv2.LINE_AA)

    # 5. Temple arms
    outer_L = pupil_L - (rim_w - 2) * u_par
    outer_R = pupil_R + (rim_w - 2) * u_par
    side_L = temple_L - 0.02 * fh * u_perp
    side_R = temple_R - 0.02 * fh * u_perp
    cv2.line(out, (int(outer_L[0]), int(outer_L[1])), (int(side_L[0]), int(side_L[1])), frame_color, max(2, thickness - 1), cv2.LINE_AA)
    cv2.line(out, (int(outer_R[0]), int(outer_R[1])), (int(side_R[0]), int(side_R[1])), frame_color, max(2, thickness - 1), cv2.LINE_AA)

    # 6. Nose pads
    pad_L = inner_L + 0.03 * fh * u_perp - 0.01 * fw * u_par
    pad_R = inner_R + 0.03 * fh * u_perp + 0.01 * fw * u_par
    cv2.circle(out, (int(pad_L[0]), int(pad_L[1])), max(1, thickness // 2), frame_bevel, -1, cv2.LINE_AA)
    cv2.circle(out, (int(pad_R[0]), int(pad_R[1])), max(1, thickness // 2), frame_bevel, -1, cv2.LINE_AA)

    return out


# -------------------------------------------------------------------------
# STAGE 10: AGE ADJUSTMENT (PHASE 4.3 REBUILD)
# -------------------------------------------------------------------------

def apply_age_adjustment(canvas, geom, age_delta, regions=None, current_age=25):
    """
    Phase 4.4: Learned Face Re-Aging Engine using FRAN ONNX model.
    Falls back gracefully to Phase 4.3 anatomical rhytid/dermal engine.
    """
    if age_delta == 0:
        return canvas

    if regions is None:
        regions = build_anatomical_region_map(canvas, geom)

    h, w = geom['h'], geom['w']
    fh, fw = geom['fh'], geom['fw']

    # ---------------------------------------------------------------------
    # PRIMARY: Learned Face Re-Aging Network (FRAN ONNX)
    # ---------------------------------------------------------------------
    fran_sess = get_fran_session()
    if fran_sess is not None:
        try:
            target_age = max(10, min(90, current_age + age_delta))
            chin_tip = geom['chin_tip']
            mid_brow = geom['mid_brow']
            nasion = geom['nasion']

            center_y = int((mid_brow[1] + chin_tip[1]) / 2.0)
            center_x = int(nasion[0])
            half_dim = int(max(fh, fw) * 0.85)

            y1 = max(0, center_y - int(half_dim * 1.15))
            y2 = min(h, center_y + int(half_dim * 0.95))
            x1 = max(0, center_x - half_dim)
            x2 = min(w, center_x + half_dim)

            crop = canvas[y1:y2, x1:x2].copy()
            ch_h, ch_w = crop.shape[:2]

            if ch_h >= 30 and ch_w >= 30:
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_512 = cv2.resize(crop_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
                img_norm = crop_512.astype(np.float32) / 255.0

                src_ch = np.full((512, 512, 1), current_age / 100.0, dtype=np.float32)
                tgt_ch = np.full((512, 512, 1), target_age / 100.0, dtype=np.float32)

                inp = np.concatenate([img_norm, src_ch, tgt_ch], axis=-1)
                inp = np.transpose(inp, (2, 0, 1))
                inp = np.expand_dims(inp, 0)

                inp_name = fran_sess.get_inputs()[0].name
                out_name = fran_sess.get_outputs()[0].name
                outs = fran_sess.run([out_name], {inp_name: inp})

                delta_512 = outs[0][0].transpose((1, 2, 0)) # (512, 512, 3) in RGB
                reaged_rgb_512 = np.clip(img_norm + delta_512 * 1.15, 0.0, 1.0)
                reaged_bgr_512 = cv2.cvtColor((reaged_rgb_512 * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
                reaged_crop = cv2.resize(reaged_bgr_512, (ch_w, ch_h), interpolation=cv2.INTER_LINEAR)

                # Spatial falloff boundary mask from FRAN assets
                mask512_path = os.path.join(os.path.dirname(__file__), 'model', 'face_reaging', 'mask512.jpg')
                if os.path.exists(mask512_path):
                    m512 = cv2.imread(mask512_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
                    spatial_falloff = cv2.resize(m512, (ch_w, ch_h), interpolation=cv2.INTER_LINEAR)
                else:
                    spatial_falloff = np.ones((ch_h, ch_w), dtype=np.float32)

                # Precision masked compositing
                skin_crop = regions['face_skin'][y1:y2, x1:x2].copy()
                if 'neck' in regions:
                    skin_crop = np.clip(skin_crop + regions['neck'][y1:y2, x1:x2], 0.0, 1.0)

                # Protect eyes, inner mouth, lips, and eyebrows
                protect = (regions['left_eye'][y1:y2, x1:x2] +
                           regions['right_eye'][y1:y2, x1:x2] +
                           regions['mouth_lips'][y1:y2, x1:x2] +
                           regions['left_eyebrow'][y1:y2, x1:x2] * 0.7 +
                           regions['right_eyebrow'][y1:y2, x1:x2] * 0.7)

                protect_dilated = cv2.dilate((protect > 0.15).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                skin_crop[protect_dilated > 0] = 0.0
                if 'hair' in regions:
                    skin_crop[regions['hair'][y1:y2, x1:x2] > 0.25] = 0.0
                if 'background' in regions:
                    skin_crop[regions['background'][y1:y2, x1:x2] > 0.3] = 0.0

                combined_mask = spatial_falloff * skin_crop
                feathered_mask = cv2.GaussianBlur(combined_mask, (15, 15), 5.0)[:, :, np.newaxis]

                # Composite learned re-aged crop
                crop_float = crop.astype(np.float32)
                aged_crop = (crop_float * (1.0 - feathered_mask) + reaged_crop.astype(np.float32) * feathered_mask).astype(np.uint8)

                out_canvas = canvas.copy()
                out_canvas[y1:y2, x1:x2] = aged_crop
                return out_canvas
        except Exception as e:
            logger.warning(f"Error during FRAN re-aging inference: {e}")
    # Fallback to procedural age adjustment if FRAN is unavailable
    return _apply_procedural_age_adjustment(canvas, geom, age_delta, regions=regions)


def _apply_procedural_age_adjustment(canvas, geom, age_delta, regions=None):
    """
    Phase 4.3 Anatomical Procedural Age Engine (Fallback & Comparison Baseline).
    """
    if age_delta == 0:
        return canvas

    if regions is None:
        regions = build_anatomical_region_map(canvas, geom)

    h, w = geom['h'], geom['w']
    fh, fw = geom['fh'], geom['fw']
    u_par, u_perp = geom['u_par'], geom['u_perp']
    mid_brow = geom['mid_brow']
    hairline_C = geom['hairline_C']
    subnasale = geom['subnasale']
    mouth_L = geom['mouth_L']
    mouth_R = geom['mouth_R']
    pupil_L = geom['pupil_L']
    pupil_R = geom['pupil_R']

    out_canvas = canvas.copy().astype(np.float32)

    if age_delta > 0:
        intensity = float(age_delta) / 20.0  # 0.25 to 1.0
        crease_layer = np.zeros((h, w), dtype=np.float32)
        highlight_layer = np.zeros((h, w), dtype=np.float32)

        # 1. Forehead Creases (3 undulating horizontal anatomical rhytids)
        forehead_span = float(np.linalg.norm(hairline_C - mid_brow))
        if forehead_span < 15.0:
            forehead_span = 0.32 * fh

        num_creases = 3 if age_delta >= 10 else 2
        for i in range(num_creases):
            t = 0.25 + i * 0.24
            center_pt = mid_brow - (t * forehead_span) * u_perp
            curve_pts = []
            for s in np.linspace(-0.36 * fw, 0.36 * fw, 50):
                undulation = (np.sin(s * 0.07 + i * 1.2) * 2.2 + np.cos(s * 0.12) * 1.0) * (fh * 0.012)
                pt = center_pt + s * u_par + undulation * u_perp
                curve_pts.append(pt)
            curve_pts = np.array(curve_pts, dtype=np.int32)
            cv2.polylines(crease_layer, [curve_pts], False, 28.0 * intensity, thickness=max(1, int(2.4 * intensity)))
            hi_pts = np.array([pt - (0.012 * fh) * u_perp for pt in curve_pts], dtype=np.int32)
            cv2.polylines(highlight_layer, [hi_pts], False, 10.0 * intensity, thickness=1)

        # 2. Nasolabial Folds (deepening grooves from alar crease down past oral commissures)
        nl_start_L = subnasale - (0.07 * fw) * u_par - (0.02 * fh) * u_perp
        nl_end_L = mouth_L - (0.05 * fw) * u_par + (0.05 * fh) * u_perp
        pts_nl_L = []
        for a in np.linspace(0.0, 1.0, 30):
            mid_curve = np.sin(a * np.pi) * (0.035 * fw)
            pt = (1.0 - a) * nl_start_L + a * nl_end_L - mid_curve * u_par
            pts_nl_L.append(pt)
        pts_nl_L = np.array(pts_nl_L, dtype=np.int32)
        cv2.polylines(crease_layer, [pts_nl_L], False, 32.0 * intensity, thickness=max(1, int(2.6 * intensity)))

        nl_start_R = subnasale + (0.07 * fw) * u_par - (0.02 * fh) * u_perp
        nl_end_R = mouth_R + (0.05 * fw) * u_par + (0.05 * fh) * u_perp
        pts_nl_R = []
        for a in np.linspace(0.0, 1.0, 30):
            mid_curve = np.sin(a * np.pi) * (0.035 * fw)
            pt = (1.0 - a) * nl_start_R + a * nl_end_R + mid_curve * u_par
            pts_nl_R.append(pt)
        pts_nl_R = np.array(pts_nl_R, dtype=np.int32)
        cv2.polylines(crease_layer, [pts_nl_R], False, 32.0 * intensity, thickness=max(1, int(2.6 * intensity)))

        # 3. Crow's Feet (lateral radiating periorbital lines)
        eye_L_outer = geom['l_eye'][0]
        eye_R_outer = geom['r_eye'][3]
        for rad_deg in [-25, 0, 25]:
            rad = np.radians(rad_deg)
            dir_L = -np.cos(rad) * u_par + np.sin(rad) * u_perp
            end_L = eye_L_outer + (0.12 * fw) * dir_L
            cv2.line(crease_layer, tuple(eye_L_outer.astype(int)), tuple(end_L.astype(int)), 20.0 * intensity, thickness=max(1, int(1.8 * intensity)))

            dir_R = np.cos(rad) * u_par + np.sin(rad) * u_perp
            end_R = eye_R_outer + (0.12 * fw) * dir_R
            cv2.line(crease_layer, tuple(eye_R_outer.astype(int)), tuple(end_R.astype(int)), 20.0 * intensity, thickness=max(1, int(1.8 * intensity)))

        # 4. Under-Eye Tear Troughs
        cv2.ellipse(crease_layer, (int(pupil_L[0]), int(pupil_L[1] + 0.075 * fh)), (int(0.12 * fw), int(0.025 * fh)), int(np.degrees(geom['angle'])), 10, 170, 18.0 * intensity, 2)
        cv2.ellipse(crease_layer, (int(pupil_R[0]), int(pupil_R[1] + 0.075 * fh)), (int(0.12 * fw), int(0.025 * fh)), int(np.degrees(geom['angle'])), 10, 170, 18.0 * intensity, 2)

        crease_layer = cv2.GaussianBlur(crease_layer, (5, 5), 1.3)
        highlight_layer = cv2.GaussianBlur(highlight_layer, (5, 5), 1.2)

        # Confine creases to face skin mask
        skin_envelope = regions['face_skin']
        crease_layer *= skin_envelope
        highlight_layer *= skin_envelope

        for c in range(3):
            out_canvas[:, :, c] = np.clip(out_canvas[:, :, c] - crease_layer + highlight_layer, 0.0, 255.0)

        # 5. Dermal micro-texture roughness & age pores
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = gray - cv2.GaussianBlur(gray, (5, 5), 1.0)
        coarse_texture = hp[:, :, np.newaxis] * (0.45 * intensity) * skin_envelope[:, :, np.newaxis]
        out_canvas = np.clip(out_canvas + coarse_texture, 0.0, 255.0)

    else:
        # Negative Age (-20..-5): Youthful rejuvenation
        intensity = float(abs(age_delta)) / 20.0

        # Bilateral dermal smoothing confined strictly to face_skin (preserves eyes, lips, nose contours)
        smooth = cv2.bilateralFilter(canvas, 11, 60, 60).astype(np.float32)
        skin_mask = regions['face_skin'][:, :, np.newaxis]
        weight = 0.65 * intensity
        out_canvas = out_canvas * (1.0 - skin_mask * weight) + smooth * (skin_mask * weight)

        # Under-eye brightening: remove tear troughs and fatigue shadows
        under_eye_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(under_eye_mask, (int(pupil_L[0]), int(pupil_L[1] + 0.075 * fh)), (int(0.14 * fw), int(0.035 * fh)), int(np.degrees(geom['angle'])), 0, 180, 1.0, -1)
        cv2.ellipse(under_eye_mask, (int(pupil_R[0]), int(pupil_R[1] + 0.075 * fh)), (int(0.14 * fw), int(0.035 * fh)), int(np.degrees(geom['angle'])), 0, 180, 1.0, -1)
        under_eye_mask = cv2.GaussianBlur(under_eye_mask, (11, 11), 3.0)[:, :, np.newaxis]
        out_canvas = np.clip(out_canvas + (16.0 * intensity) * under_eye_mask, 0.0, 255.0)

    return out_canvas.astype(np.uint8)


# -------------------------------------------------------------------------
# STAGE 10.5: STRUCTURAL LANDMARK MORPH, OCULAR/SKIN/DERMAL SYNTHESIS
# -------------------------------------------------------------------------

def _is_active(val):
    return bool(val) and str(val).strip().lower() not in ('', 'keep original', 'none', 'natural / normal')


def _apply_landmark_structure_morph(canvas, geom, cfg):
    """
    Unified Delaunay piecewise-affine landmark morph driven by Sections B, C (geometry),
    D (Nose), E (Mouth & Lips), Gender, and Ear Shape/Size controls.
    Executes in a single geometric pass to prevent multi-pass interpolation blur.
    """
    h, w = geom['h'], geom['w']
    fw, fh = float(geom['fw']), float(geom['fh'])
    u_par = geom['u_par'].astype(np.float32)
    u_perp = geom['u_perp'].astype(np.float32)

    chin = geom['chin'].astype(np.float32).copy()
    l_brow = geom['l_brow'].astype(np.float32).copy()
    r_brow = geom['r_brow'].astype(np.float32).copy()
    l_eye = geom['l_eye'].astype(np.float32).copy()
    r_eye = geom['r_eye'].astype(np.float32).copy()
    nose_tip = geom['nose_tip'].astype(np.float32).copy()
    nasion = geom['nasion'].astype(np.float32).copy()
    subnasale = geom['subnasale'].astype(np.float32).copy()
    lips = geom['lips'].astype(np.float32).copy()
    hairline_C = geom['hairline_C'].astype(np.float32).copy()
    temple_L = geom['temple_L'].astype(np.float32).copy()
    temple_R = geom['temple_R'].astype(np.float32).copy()
    ear_L = geom['ear_L'].astype(np.float32).copy()
    ear_R = geom['ear_R'].astype(np.float32).copy()

    src_pts = np.vstack([
        chin, l_brow, r_brow, l_eye, r_eye, nose_tip,
        [nasion, subnasale, hairline_C, temple_L, temple_R, ear_L, ear_R],
        lips[:12]
    ]).astype(np.float32)

    d_chin = chin.copy()
    d_lbrow = l_brow.copy()
    d_rbrow = r_brow.copy()
    d_leye = l_eye.copy()
    d_reye = r_eye.copy()
    d_ntip = nose_tip.copy()
    d_nasion = nasion.copy()
    d_sub = subnasale.copy()
    d_hair = hairline_C.copy()
    d_tempL = temple_L.copy()
    d_tempR = temple_R.copy()
    d_earL = ear_L.copy()
    d_earR = ear_R.copy()
    d_lips = lips[:12].copy()

    # Helper to shift left/right contour symmetrically relative to nose bridge center
    cx = float(nasion[0])

    # 1. Gender dimorphism cues (if explicitly altered)
    g_low = str(cfg.get('gender', '')).strip().lower()
    if g_low == 'male':
        for i in [3, 4, 5]:
            d_chin[i] -= 0.025 * fw * u_par
        for i in [11, 12, 13]:
            d_chin[i] += 0.025 * fw * u_par
        d_lbrow += 0.010 * fh * u_perp
        d_rbrow += 0.010 * fh * u_perp
    elif g_low == 'female':
        for i in [3, 4, 5]:
            d_chin[i] += 0.024 * fw * u_par
        for i in [11, 12, 13]:
            d_chin[i] -= 0.024 * fw * u_par
        d_lbrow[2:4] -= 0.015 * fh * u_perp
        d_rbrow[1:3] -= 0.015 * fh * u_perp

    # 2. Section B: Face Shape, Forehead, Jawline, Chin, Cheeks
    fs = str(cfg.get('face_shape', '')).strip().lower()
    if 'round' in fs:
        for i in range(2, 6):
            d_chin[i] -= 0.042 * fw * u_par
        for i in range(11, 15):
            d_chin[i] += 0.042 * fw * u_par
        for i in range(6, 11):
            d_chin[i] -= 0.022 * fh * u_perp
    elif 'oval' in fs:
        for i in range(3, 6):
            d_chin[i] += 0.022 * fw * u_par
        for i in range(11, 14):
            d_chin[i] -= 0.022 * fw * u_par
        for i in range(6, 11):
            d_chin[i] += 0.020 * fh * u_perp
    elif 'square' in fs:
        for i in [3, 4, 5]:
            d_chin[i] -= 0.052 * fw * u_par + 0.012 * fh * u_perp
        for i in [11, 12, 13]:
            d_chin[i] += 0.052 * fw * u_par + 0.012 * fh * u_perp
        d_chin[6] -= 0.015 * fw * u_par
        d_chin[10] += 0.015 * fw * u_par
    elif 'diamond' in fs:
        for i in [1, 2]:
            d_chin[i] -= 0.038 * fw * u_par
        for i in [14, 15]:
            d_chin[i] += 0.038 * fw * u_par
        d_tempL += 0.032 * fw * u_par
        d_tempR -= 0.032 * fw * u_par
        for i in range(5, 8):
            d_chin[i] += 0.032 * fw * u_par
        for i in range(9, 12):
            d_chin[i] -= 0.032 * fw * u_par
    elif 'heart' in fs:
        d_tempL -= 0.035 * fw * u_par
        d_tempR += 0.035 * fw * u_par
        for i in range(5, 8):
            d_chin[i] += 0.042 * fw * u_par
        for i in range(9, 12):
            d_chin[i] -= 0.042 * fw * u_par
        d_chin[8] += 0.020 * fh * u_perp
    elif 'rectangular' in fs or 'long' in fs:
        for i in range(5, 12):
            d_chin[i] += 0.044 * fh * u_perp
        d_hair -= 0.022 * fh * u_perp
        if 'long' in fs:
            for i in range(1, 5):
                d_chin[i] += 0.028 * fw * u_par
            for i in range(12, 16):
                d_chin[i] -= 0.028 * fw * u_par

    fh_sh = str(cfg.get('forehead_shape', '')).strip().lower()
    if 'broad' in fh_sh:
        d_tempL -= 0.040 * fw * u_par
        d_tempR += 0.040 * fw * u_par
    elif 'narrow' in fh_sh:
        d_tempL += 0.040 * fw * u_par
        d_tempR -= 0.040 * fw * u_par
    elif 'high' in fh_sh:
        d_hair -= 0.045 * fh * u_perp
    elif 'low' in fh_sh:
        d_hair += 0.038 * fh * u_perp

    jaw = str(cfg.get('jawline', '')).strip().lower()
    if 'soft' in jaw:
        d_chin[4] += 0.030 * fw * u_par
        d_chin[5] += 0.022 * fw * u_par
        d_chin[12] -= 0.030 * fw * u_par
        d_chin[11] -= 0.022 * fw * u_par
    elif 'defined' in jaw or 'wide' in jaw:
        d_chin[4] -= 0.042 * fw * u_par
        d_chin[5] -= 0.030 * fw * u_par
        d_chin[12] += 0.042 * fw * u_par
        d_chin[11] += 0.030 * fw * u_par
    elif 'narrow' in jaw:
        for i in range(3, 7):
            d_chin[i] += 0.042 * fw * u_par
        for i in range(10, 14):
            d_chin[i] -= 0.042 * fw * u_par

    chin_s = str(cfg.get('chin_shape', '')).strip().lower()
    if 'pointed' in chin_s:
        d_chin[7] += 0.028 * fw * u_par
        d_chin[9] -= 0.028 * fw * u_par
        d_chin[8] += 0.032 * fh * u_perp
    elif 'square' in chin_s:
        d_chin[6] -= 0.026 * fw * u_par
        d_chin[7] -= 0.026 * fw * u_par + 0.010 * fh * u_perp
        d_chin[9] += 0.026 * fw * u_par + 0.010 * fh * u_perp
        d_chin[10] += 0.026 * fw * u_par
    elif 'rounded' in chin_s:
        d_chin[8] -= 0.018 * fh * u_perp

    chk = str(cfg.get('cheek_structure', '')).strip().lower()
    if 'full' in chk:
        for i in [1, 2, 3]:
            d_chin[i] -= 0.032 * fw * u_par
        for i in [13, 14, 15]:
            d_chin[i] += 0.032 * fw * u_par
    elif 'slim' in chk:
        for i in [1, 2, 3]:
            d_chin[i] += 0.034 * fw * u_par
        for i in [13, 14, 15]:
            d_chin[i] -= 0.034 * fw * u_par

    cb = str(cfg.get('cheekbones', '')).strip().lower()
    if 'prominent' in cb:
        d_chin[1] -= 0.030 * fw * u_par + 0.015 * fh * u_perp
        d_chin[15] += 0.030 * fw * u_par - 0.015 * fh * u_perp
    elif 'low' in cb:
        d_chin[1] += 0.024 * fw * u_par
        d_chin[15] -= 0.024 * fw * u_par

    # 3. Section C: Eye Size, Spacing, Shape & Brow Shape
    eye_cL = d_leye.mean(axis=0)
    eye_cR = d_reye.mean(axis=0)
    es = str(cfg.get('eye_size', '')).strip().lower()
    if es == 'small':
        d_leye = eye_cL + (d_leye - eye_cL) * 0.85
        d_reye = eye_cR + (d_reye - eye_cR) * 0.85
    elif es == 'large':
        d_leye = eye_cL + (d_leye - eye_cL) * 1.18
        d_reye = eye_cR + (d_reye - eye_cR) * 1.18

    esp = str(cfg.get('eye_spacing', '')).strip().lower()
    if 'close' in esp:
        d_leye += 0.026 * fw * u_par
        d_lbrow += 0.020 * fw * u_par
        d_reye -= 0.026 * fw * u_par
        d_rbrow -= 0.020 * fw * u_par
    elif 'wide' in esp:
        d_leye -= 0.030 * fw * u_par
        d_lbrow -= 0.024 * fw * u_par
        d_reye += 0.030 * fw * u_par
        d_rbrow += 0.024 * fw * u_par

    esh = str(cfg.get('eye_shape', '')).strip().lower()
    if 'round' in esh:
        d_leye[[1, 2]] -= 0.012 * fh * u_perp
        d_leye[[4, 5]] += 0.012 * fh * u_perp
        d_reye[[1, 2]] -= 0.012 * fh * u_perp
        d_reye[[4, 5]] += 0.012 * fh * u_perp
    elif 'almond' in esh:
        d_leye[0] -= 0.012 * fh * u_perp + 0.010 * fw * u_par
        d_reye[3] -= 0.012 * fh * u_perp - 0.010 * fw * u_par
    elif 'hooded' in esh:
        d_lbrow += 0.015 * fh * u_perp
        d_rbrow += 0.015 * fh * u_perp
        d_leye[[1, 2]] += 0.008 * fh * u_perp
        d_reye[[1, 2]] += 0.008 * fh * u_perp

    ebs = str(cfg.get('eyebrow_shape', '')).strip().lower()
    if 'arched' in ebs:
        d_lbrow[2] -= 0.026 * fh * u_perp
        d_lbrow[1] -= 0.015 * fh * u_perp
        d_rbrow[2] -= 0.026 * fh * u_perp
        d_rbrow[3] -= 0.015 * fh * u_perp
    elif 'straight' in ebs:
        y_l = d_lbrow[:, 1].mean()
        y_r = d_rbrow[:, 1].mean()
        d_lbrow[:, 1] = d_lbrow[:, 1] * 0.35 + y_l * 0.65
        d_rbrow[:, 1] = d_rbrow[:, 1] * 0.35 + y_r * 0.65
    elif 'rounded' in ebs:
        d_lbrow[1:4] -= 0.014 * fh * u_perp
        d_rbrow[1:4] -= 0.014 * fh * u_perp

    # 4. Section D: Nose Shape, Length, Width, Bridge, Nostrils
    nose_c = d_sub.copy()
    nl = str(cfg.get('nose_length', '')).strip().lower()
    if nl == 'short':
        d_ntip -= 0.036 * fh * u_perp
        d_sub -= 0.036 * fh * u_perp
    elif nl == 'long':
        d_ntip += 0.038 * fh * u_perp
        d_sub += 0.038 * fh * u_perp

    nsh = str(cfg.get('nose_shape', '')).strip().lower()
    if 'aquiline' in nsh or 'hooked' in nsh:
        d_ntip[2] += 0.026 * fh * u_perp
        d_sub += 0.022 * fh * u_perp
    elif 'button' in nsh or 'upturned' in nsh:
        d_ntip -= 0.026 * fh * u_perp
        d_sub -= 0.020 * fh * u_perp
    elif 'bulbous' in nsh:
        d_ntip[0] -= 0.025 * fw * u_par
        d_ntip[4] += 0.025 * fw * u_par
        d_ntip[2] += 0.012 * fh * u_perp

    nw = str(cfg.get('nose_width', '')).strip().lower()
    ns_trig = str(cfg.get('nostril_shape', '')).strip().lower()
    nose_scale_x = 1.0
    if nw == 'narrow' or ns_trig == 'narrow':
        nose_scale_x = 0.83
    elif nw == 'wide' or 'flared' in ns_trig:
        nose_scale_x = 1.19
    if nose_scale_x != 1.0:
        for i in range(len(d_ntip)):
            d_ntip[i, 0] = nose_c[0] + (d_ntip[i, 0] - nose_c[0]) * nose_scale_x

    # 5. Section E: Mouth Width, Lip Shape, Upper/Lower Lip Thickness
    lip_c = d_lips.mean(axis=0)
    mw = str(cfg.get('mouth_width', '')).strip().lower()
    lsh = str(cfg.get('lip_shape', '')).strip().lower()
    lip_w_mult = 0.85 if mw == 'narrow' else (1.16 if (mw == 'wide' or lsh == 'wide') else 1.0)
    if lip_w_mult != 1.0:
        d_lips[:, 0] = lip_c[0] + (d_lips[:, 0] - lip_c[0]) * lip_w_mult

    lt = str(cfg.get('lip_thickness', '')).strip().lower()
    ul = str(cfg.get('upper_lip', '')).strip().lower()
    ll = str(cfg.get('lower_lip', '')).strip().lower()
    up_mult = 1.26 if ('full' in ul or ('full' in lt and ul in ('', 'keep original'))) else (0.78 if ('thin' in ul or ('thin' in lt and ul in ('', 'keep original'))) else 1.0)
    lo_mult = 1.28 if ('full' in ll or ('full' in lt and ll in ('', 'keep original'))) else (0.78 if ('thin' in ll or ('thin' in lt and ll in ('', 'keep original'))) else 1.0)
    if up_mult != 1.0:
        for i in range(1, 6):
            d_lips[i, 1] = lip_c[1] + (d_lips[i, 1] - lip_c[1]) * up_mult
    if lo_mult != 1.0:
        for i in range(7, 12):
            d_lips[i, 1] = lip_c[1] + (d_lips[i, 1] - lip_c[1]) * lo_mult

    if 'bow' in lsh:
        d_lips[2] -= 0.010 * fh * u_perp
        d_lips[4] -= 0.010 * fh * u_perp
        d_lips[3] += 0.005 * fh * u_perp
    elif 'flat' in lsh:
        y_top = d_lips[1:6, 1].mean()
        d_lips[2:5, 1] = y_top

    # 6. Section H: Ear Size / Shape
    esize = str(cfg.get('ear_size', '')).strip().lower()
    eshape = str(cfg.get('ear_shape', '')).strip().lower()
    if esize == 'large' or 'prominent' in eshape or 'detached' in eshape:
        d_earL -= 0.036 * fw * u_par
        d_earR += 0.036 * fw * u_par
    elif esize == 'small' or 'narrow' in eshape or 'attached' in eshape:
        d_earL += 0.028 * fw * u_par
        d_earR -= 0.028 * fw * u_par

    dst_pts = np.vstack([
        d_chin, d_lbrow, d_rbrow, d_leye, d_reye, d_ntip,
        [d_nasion, d_sub, d_hair, d_tempL, d_tempR, d_earL, d_earR],
        d_lips
    ]).astype(np.float32)

    max_disp = float(np.max(np.linalg.norm(dst_pts - src_pts, axis=1)))
    if max_disp < 0.45:
        return canvas

    # Fixed border anchor grid to lock outer background & collar cleanly
    bx = [0, w // 4, w // 2, (3 * w) // 4, w - 1]
    by = [0, h // 4, h // 2, (3 * h) // 4, h - 1]
    border = []
    for x in bx:
        border.append([x, 0])
        border.append([x, h - 1])
    for y in by[1:-1]:
        border.append([0, y])
        border.append([w - 1, y])
    border_pts = np.array(border, dtype=np.float32)

    all_src = np.vstack([src_pts, border_pts])
    all_dst = np.vstack([dst_pts, border_pts])

    warped = piecewise_affine_warp(canvas, all_src, all_dst, canvas.shape)
    # Also draw nose bridge shading tweak if High / Broad bridge
    nb = str(cfg.get('nose_bridge', '')).strip().lower()
    if nb == 'high':
        bridge_mask = np.zeros((h, w), dtype=np.float32)
        p1 = tuple(np.int32(d_nasion))
        p2 = tuple(np.int32(d_ntip[2]))
        cv2.line(bridge_mask, p1, p2, 1.0, max(2, int(0.03 * fw)))
        bridge_mask = cv2.GaussianBlur(bridge_mask, (9, 9), 2.5)[:, :, np.newaxis]
        warped = np.clip(warped.astype(np.float32) + 16.0 * bridge_mask, 0, 255).astype(np.uint8)
    elif nb == 'broad':
        bridge_mask = np.zeros((h, w), dtype=np.float32)
        p1 = tuple(np.int32(d_nasion))
        p2 = tuple(np.int32(d_ntip[2]))
        cv2.line(bridge_mask, p1, p2, 1.0, max(4, int(0.06 * fw)))
        bridge_mask = cv2.GaussianBlur(bridge_mask, (11, 11), 3.0)[:, :, np.newaxis]
        warped = np.clip(warped.astype(np.float32) - 10.0 * bridge_mask, 0, 255).astype(np.uint8)
    return warped


def _apply_skin_and_complexion(canvas, geom, regions, cfg):
    """Adjusts skin tone (LAB lightness/warmth) and dermal smoothness strictly inside skin mask."""
    st = str(cfg.get('skin_tone', '')).strip().lower()
    comp = str(cfg.get('complexion', '')).strip().lower()
    if not (_is_active(st) or _is_active(comp)):
        return canvas

    skin_mask = np.clip(regions['face_skin'] + regions.get('neck', 0) + regions.get('ears', 0) * 0.7, 0.0, 1.0)
    # Strictly exclude eyes, brows, mouth/lips, hair
    for excl in ('left_eye', 'right_eye', 'left_eyebrow', 'right_eyebrow', 'mouth_lips'):
        if excl in regions:
            skin_mask *= (1.0 - np.clip(regions[excl], 0.0, 1.0))
    skin_mask = cv2.GaussianBlur(skin_mask, (9, 9), 2.0)[:, :, np.newaxis]

    out = canvas.astype(np.float32)
    lab = cv2.cvtColor(canvas, cv2.COLOR_BGR2LAB).astype(np.float32)

    tone_deltas = {
        'fair': (+26.0, +2.0, -3.0),
        'light': (+16.0, +2.0, +2.0),
        'medium': (-4.0, +3.0, +8.0),
        'olive': (-10.0, -3.0, +12.0),
        'brown': (-28.0, +6.0, +16.0),
        'dark': (-46.0, +5.0, +12.0),
    }
    if st in tone_deltas:
        dL, dA, dB = tone_deltas[st]
        lab[:, :, 0] = np.clip(lab[:, :, 0] + dL, 12.0, 248.0)
        lab[:, :, 1] = np.clip(lab[:, :, 1] + dA, 100.0, 160.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + dB, 105.0, 175.0)
        toned = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        out = out * (1.0 - skin_mask) + toned * skin_mask

    if 'clear' in comp or 'smooth' in comp:
        sm = cv2.bilateralFilter(np.clip(out, 0, 255).astype(np.uint8), 9, 45, 45).astype(np.float32)
        out = out * (1.0 - skin_mask * 0.55) + sm * (skin_mask * 0.55)
    elif 'weathered' in comp or 'textured' in comp:
        gray = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = (gray - cv2.GaussianBlur(gray, (5, 5), 1.0))[:, :, np.newaxis]
        out = np.clip(out + hp * 0.55 * skin_mask, 0.0, 255.0)
    elif 'pale' in comp:
        out = out * (1.0 - skin_mask * 0.25) + np.clip(out + 18.0, 0, 255) * (skin_mask * 0.25)
    elif 'warm tan' in comp or 'wheatish' in comp:
        lab2 = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab2[:, :, 0] = np.clip(lab2[:, :, 0] - 8.0, 10, 245)
        lab2[:, :, 2] = np.clip(lab2[:, :, 2] + 10.0, 110, 175)
        tan_bgr = cv2.cvtColor(np.clip(lab2, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        out = out * (1.0 - skin_mask) + tan_bgr * skin_mask

    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_ocular_and_brow_pigment(canvas, geom, regions, cfg):
    """Adjusts iris colour, eyebrow thickness/colour, and upper eyelash density."""
    eye_col = str(cfg.get('eye_color', '')).strip().lower()
    eb_thick = str(cfg.get('eyebrow_thickness', '')).strip().lower()
    eb_col = str(cfg.get('eyebrow_color', '')).strip().lower()
    lashes = str(cfg.get('eyelashes', '')).strip().lower()

    if not any(_is_active(x) for x in (eye_col, eb_thick, eb_col, lashes)):
        return canvas

    out = canvas.copy()
    h, w = geom['h'], geom['w']
    fw, fh = float(geom['fw']), float(geom['fh'])

    # 1. Iris Pigment Recoloration
    iris_palettes = {
        'dark brown': (28, 36, 56),
        'light brown / hazel': (42, 92, 128),
        'black': (18, 18, 22),
        'blue': (175, 118, 52),
        'green': (76, 132, 74),
        'grey': (142, 136, 130),
    }
    if eye_col in iris_palettes:
        target_bgr = np.array(iris_palettes[eye_col], dtype=np.float32)
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for eye_pts, p_center in ((geom['l_eye'], geom['pupil_L']), (geom['r_eye'], geom['pupil_R'])):
            eye_poly = cv2.convexHull(np.int32(eye_pts))
            eye_mask = np.zeros((h, w), dtype=np.float32)
            cv2.fillPoly(eye_mask, [eye_poly], 1.0)
            eye_w = float(np.linalg.norm(eye_pts[3] - eye_pts[0]))
            iris_r = max(3, int(eye_w * 0.23))
            pupil_r = max(1, int(iris_r * 0.42))
            iris_ring = np.zeros((h, w), dtype=np.float32)
            cv2.circle(iris_ring, (int(p_center[0]), int(p_center[1])), iris_r, 1.0, -1, cv2.LINE_AA)
            cv2.circle(iris_ring, (int(p_center[0]), int(p_center[1])), pupil_r, 0.0, -1, cv2.LINE_AA)
            # Restrict to darker non-sclera pixels inside eye contour
            non_sclera = np.clip((205.0 - gray) / 65.0, 0.0, 1.0)
            m = cv2.GaussianBlur(iris_ring * eye_mask * non_sclera, (3, 3), 0.8)[:, :, np.newaxis]
            lum = (gray / 140.0)[:, :, np.newaxis]
            colored = np.clip(target_bgr * np.clip(lum, 0.45, 1.45), 8.0, 235.0)
            out = np.clip(out.astype(np.float32) * (1.0 - m * 0.72) + colored * (m * 0.72), 0, 255).astype(np.uint8)

    # 2. Eyebrow Thickness & Pigment
    brow_mask = np.clip(regions['left_eyebrow'] + regions['right_eyebrow'], 0.0, 1.0)
    if eb_thick == 'thin':
        # Lightly blend upper/lower brow margin toward local skin tone
        eroded = cv2.erode(brow_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5)))
        trim = cv2.GaussianBlur(np.clip(brow_mask - eroded, 0.0, 1.0), (5, 5), 1.0)[:, :, np.newaxis]
        skin = np.array(geom['skin_bgr'], dtype=np.float32)
        out = np.clip(out.astype(np.float32) * (1.0 - trim * 0.65) + skin * (trim * 0.65), 0, 255).astype(np.uint8)
        brow_mask = eroded
    elif 'thick' in eb_thick or 'bushy' in eb_thick:
        dil = cv2.dilate(brow_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        extra = np.clip(dil - brow_mask, 0.0, 1.0)
        rng = np.random.default_rng(19)
        hair_g = rng.uniform(0.35, 0.85, (h, w)).astype(np.float32)
        m_ext = cv2.GaussianBlur(extra * hair_g, (3, 3), 0.7)[:, :, np.newaxis]
        out = np.clip(out.astype(np.float32) * (1.0 - m_ext * 0.55) + np.array([28.0, 30.0, 34.0], dtype=np.float32) * (m_ext * 0.55), 0, 255).astype(np.uint8)
        brow_mask = dil

    if _is_active(eb_col):
        brow_palette = {
            'black': 'Jet Black',
            'dark brown': 'Dark Brown',
            'light brown': 'Light Brown',
            'grey / salt & pepper': 'Salt & Pepper',
            'blonde': 'Blonde',
        }
        mapped = brow_palette.get(eb_col, 'Dark Brown')
        out = _tint_hair_bgr(out, cv2.GaussianBlur(brow_mask, (5, 5), 1.0), mapped)

    # 3. Upper Eyelash Density
    if 'thick' in lashes or 'prominent' in lashes or 'dense' in lashes:
        lash_mask = np.zeros((h, w), dtype=np.float32)
        t_px = max(2, int(round(0.010 * fh))) if 'prominent' in lashes else max(1, int(round(0.007 * fh)))
        for eye_pts in (geom['l_eye'], geom['r_eye']):
            upper_arc = np.int32(eye_pts[:4])
            cv2.polylines(lash_mask, [upper_arc], False, 1.0, thickness=t_px, lineType=cv2.LINE_AA)
        lash_mask = cv2.GaussianBlur(lash_mask, (3, 3), 0.7)[:, :, np.newaxis]
        out = np.clip(out.astype(np.float32) * (1.0 - lash_mask * 0.62) + 18.0 * (lash_mask * 0.62), 0, 255).astype(np.uint8)

    return out


def _apply_hairline_and_baldness(canvas, geom, regions, cfg, skin_bgr, bg_bgr):
    """Handles Hairline shape, partial/temple baldness, texture cues, and Keep-Original hair tinting."""
    h, w = geom['h'], geom['w']
    fw, fh = float(geom['fw']), float(geom['fh'])
    u_par, u_perp = geom['u_par'], geom['u_perp']
    hl_C = geom['hairline_C']
    out = canvas.copy()

    hair_style = cfg.get('hair_style', 'Keep Original')
    hair_color = cfg.get('hair_color', 'Keep Original')
    baldness = str(cfg.get('baldness', '')).strip().lower()
    hairline = str(cfg.get('hairline', '')).strip().lower()
    htex = str(cfg.get('hair_texture', '')).strip().lower()

    # Keep Original hairstyle + modified color/texture
    if hair_style == 'Keep Original' and baldness != 'completely bald':
        hair_mask = regions.get('hair', np.zeros((h, w), dtype=np.float32))
        if _is_active(hair_color) and np.max(hair_mask) > 0.1:
            out = _tint_hair_bgr(out, hair_mask, hair_color)
        if 'coarse' in htex or 'curly' in htex:
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hp = (gray - cv2.GaussianBlur(gray, (5, 5), 1.0))[:, :, np.newaxis]
            hm = hair_mask[:, :, np.newaxis]
            out = np.clip(out.astype(np.float32) + hp * 0.45 * hm, 0, 255).astype(np.uint8)
        elif 'smooth' in htex or 'straight' in htex:
            sm = cv2.bilateralFilter(out, 9, 45, 45).astype(np.float32)
            hm = hair_mask[:, :, np.newaxis]
            out = np.clip(out.astype(np.float32) * (1.0 - hm * 0.45) + sm * (hm * 0.45), 0, 255).astype(np.uint8)

    # Receding hairline / M-shaped / High Forehead / Thinning Crown / Partially Bald
    recede_mask = np.zeros((h, w), dtype=np.float32)
    if 'receding' in hairline or 'receding' in baldness or 'partially' in baldness or 'high forehead' in hairline or 'thinning' in baldness:
        tL = hl_C - 0.25 * fw * u_par - 0.04 * fh * u_perp
        tR = hl_C + 0.25 * fw * u_par - 0.04 * fh * u_perp
        cv2.ellipse(recede_mask, (int(tL[0]), int(tL[1])), (int(0.16 * fw), int(0.09 * fh)), 0, 0, 360, 1.0, -1)
        cv2.ellipse(recede_mask, (int(tR[0]), int(tR[1])), (int(0.16 * fw), int(0.09 * fh)), 0, 0, 360, 1.0, -1)
        if 'high' in hairline or 'partially' in baldness:
            top_c = hl_C - 0.08 * fh * u_perp
            cv2.ellipse(recede_mask, (int(top_c[0]), int(top_c[1])), (int(0.28 * fw), int(0.11 * fh)), 0, 0, 360, 1.0, -1)
        if 'thinning' in baldness:
            crown_c = hl_C - 0.14 * fh * u_perp
            cv2.ellipse(recede_mask, (int(crown_c[0]), int(crown_c[1])), (int(0.20 * fw), int(0.09 * fh)), 0, 0, 360, 0.72, -1)
        recede_mask = cv2.GaussianBlur(recede_mask, (17, 17), 5.0)[:, :, np.newaxis]
        skin_tone = np.array(skin_bgr, dtype=np.float32)
        out = np.clip(out.astype(np.float32) * (1.0 - recede_mask * 0.78) + skin_tone * (recede_mask * 0.78), 0, 255).astype(np.uint8)
    elif 'widow' in hairline:
        peak = np.array([
            hl_C - 0.10 * fw * u_par - 0.03 * fh * u_perp,
            hl_C + 0.10 * fw * u_par - 0.03 * fh * u_perp,
            hl_C + 0.065 * fh * u_perp,
        ], dtype=np.int32)
        peak_m = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(peak_m, [peak], 1.0)
        peak_m = cv2.GaussianBlur(peak_m, (7, 7), 1.8)[:, :, np.newaxis]
        dark_tone = np.array([32.0, 32.0, 36.0], dtype=np.float32)
        out = np.clip(out.astype(np.float32) * (1.0 - peak_m * 0.70) + dark_tone * (peak_m * 0.70), 0, 255).astype(np.uint8)

    return out


def _apply_facial_hair_extended(canvas, geom, regions, cfg):
    """Synthesizes Goatee, tapered Sideburns, and Thin/Thick Moustache variants."""
    out = canvas.copy()
    h, w = geom['h'], geom['w']
    fw, fh = float(geom['fw']), float(geom['fh'])
    u_par, u_perp = geom['u_par'], geom['u_perp']
    b_style = str(cfg.get('beard_style', '')).strip().lower()
    m_style = str(cfg.get('moustache_style', '')).strip().lower()
    sideburns = str(cfg.get('sideburns', '')).strip().lower()
    hcol = str(cfg.get('hair_color', '')).strip().lower()

    hair_bgr = np.array([30.0, 32.0, 36.0], dtype=np.float32)
    if 'grey' in hcol or 'white' in hcol:
        hair_bgr = np.array([155.0, 155.0, 158.0], dtype=np.float32)
    elif 'blonde' in hcol:
        hair_bgr = np.array([85.0, 132.0, 156.0], dtype=np.float32)
    elif 'brown' in hcol:
        hair_bgr = np.array([42.0, 56.0, 74.0], dtype=np.float32)

    rng = np.random.default_rng(77)

    # Goatee (chin + soul patch around vermilion border)
    if 'goatee' in b_style:
        g_mask = np.zeros((h, w), dtype=np.float32)
        pts = np.vstack([
            [geom['mouth_L'] + 0.04 * fh * u_perp],
            [geom['chin'][7] + 0.02 * fh * u_perp],
            [geom['chin'][8] + 0.03 * fh * u_perp],
            [geom['chin'][9] + 0.02 * fh * u_perp],
            [geom['mouth_R'] + 0.04 * fh * u_perp],
            [geom['bottom_lip'][3] + 0.015 * fh * u_perp],
        ])
        cv2.fillPoly(g_mask, [cv2.convexHull(np.int32(pts))], 1.0)
        cv2.fillPoly(g_mask, [cv2.convexHull(np.int32(geom['lips']))], 0.0)
        g_mask = cv2.GaussianBlur(g_mask, (9, 9), 2.5)
        grain = rng.uniform(0.70, 1.0, (h, w)).astype(np.float32)
        gm = np.clip(g_mask * grain, 0.0, 1.0)[:, :, np.newaxis]
        out = np.clip(out.astype(np.float32) * (1.0 - gm * 0.68) + hair_bgr * (gm * 0.68), 0, 255).astype(np.uint8)

    # Moustache styles (Thin / Pencil vs Thick / Handlebar)
    if _is_active(m_style) and cfg.get('facial_hair') in ('Moustache', 'Beard + Moustache', 'Keep Original'):
        if 'thin' in m_style or 'pencil' in m_style:
            m_mask = np.zeros((h, w), dtype=np.float32)
            p_m = np.int32([geom['mouth_L'] - 0.015 * fh * u_perp, geom['subnasale'] + 0.015 * fh * u_perp, geom['mouth_R'] - 0.015 * fh * u_perp])
            cv2.polylines(m_mask, [p_m], False, 1.0, max(2, int(0.016 * fh)), cv2.LINE_AA)
            cv2.fillPoly(m_mask, [cv2.convexHull(np.int32(geom['lips']))], 0.0)
            mm = cv2.GaussianBlur(m_mask, (3, 3), 0.9)[:, :, np.newaxis]
            out = np.clip(out.astype(np.float32) * (1.0 - mm * 0.72) + hair_bgr * (mm * 0.72), 0, 255).astype(np.uint8)
        elif 'handlebar' in m_style or 'thick' in m_style:
            m_mask = np.zeros((h, w), dtype=np.float32)
            curl_L = geom['mouth_L'] - 0.03 * fw * u_par - 0.02 * fh * u_perp
            curl_R = geom['mouth_R'] + 0.03 * fw * u_par - 0.02 * fh * u_perp
            pts_hb = np.int32([curl_L, geom['mouth_L'], geom['subnasale'] + 0.01 * fh * u_perp, geom['mouth_R'], curl_R])
            cv2.polylines(m_mask, [pts_hb], False, 1.0, max(3, int(0.032 * fh)), cv2.LINE_AA)
            cv2.fillPoly(m_mask, [cv2.convexHull(np.int32(geom['lips']))], 0.0)
            mm = cv2.GaussianBlur(m_mask, (5, 5), 1.2)[:, :, np.newaxis]
            out = np.clip(out.astype(np.float32) * (1.0 - mm * 0.75) + hair_bgr * (mm * 0.75), 0, 255).astype(np.uint8)

    # Tapered Sideburns (Medium vs Long / Thick)
    if sideburns in ('medium', 'long / thick'):
        sb_mask = np.zeros((h, w), dtype=np.float32)
        sb_len = 0.24 * fh if 'long' in sideburns else 0.14 * fh
        sb_w = max(3, int(0.038 * fw)) if 'long' in sideburns else max(2, int(0.024 * fw))
        for start_pt, sign in ((geom['temple_L'], +1), (geom['temple_R'], -1)):
            s1 = start_pt + 0.02 * fh * u_perp + sign * 0.01 * fw * u_par
            s2 = s1 + sb_len * u_perp + sign * 0.02 * fw * u_par
            cv2.line(sb_mask, (int(s1[0]), int(s1[1])), (int(s2[0]), int(s2[1])), 1.0, sb_w, cv2.LINE_AA)
        grain = rng.uniform(0.65, 1.0, (h, w)).astype(np.float32)
        sm = cv2.GaussianBlur(sb_mask * grain, (5, 5), 1.3)[:, :, np.newaxis]
        out = np.clip(out.astype(np.float32) * (1.0 - sm * 0.65) + hair_bgr * (sm * 0.65), 0, 255).astype(np.uint8)

    return out


def _apply_dermal_features(canvas, geom, regions, cfg):
    """Places landmark-anchored Wrinkles, Scars, Moles, Birthmarks, and Facial/Neck Tattoos."""
    out = canvas.copy().astype(np.float32)
    h, w = geom['h'], geom['w']
    fw, fh = float(geom['fw']), float(geom['fh'])
    u_par, u_perp = geom['u_par'], geom['u_perp']
    skin_env = regions.get('face_skin', np.ones((h, w), dtype=np.float32))

    # 1. Explicit Wrinkles level override (independent of age slider)
    wr = str(cfg.get('wrinkles', '')).strip().lower()
    if _is_active(wr):
        if 'minimal' in wr or 'smooth' in wr:
            sm = cv2.bilateralFilter(canvas, 9, 50, 50).astype(np.float32)
            m = skin_env[:, :, np.newaxis] * 0.50
            out = out * (1.0 - m) + sm * m
        else:
            strength = 0.38 if 'light' in wr else (0.72 if 'moderate' in wr else 1.0)
            crease = np.zeros((h, w), dtype=np.float32)
            for frac in (0.14, 0.21, 0.28):
                yc = geom['mid_brow'] - frac * fh * u_perp
                p1 = yc - 0.28 * fw * u_par
                p2 = yc + 0.28 * fw * u_par
                cv2.line(crease, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 26.0 * strength, max(1, int(1.6 * strength)), cv2.LINE_AA)
            crease = cv2.GaussianBlur(crease, (5, 5), 1.2) * skin_env
            out = np.clip(out - crease[:, :, np.newaxis], 0, 255)

    # 2. Scars
    scar = str(cfg.get('scars', '')).strip().lower()
    if _is_active(scar):
        scar_mask = np.zeros((h, w), dtype=np.float32)
        if 'left cheek' in scar:
            c = geom['l_eye'][4] + 0.14 * fh * u_perp - 0.04 * fw * u_par
            cv2.line(scar_mask, tuple(np.int32(c - 0.07 * fw * u_par)), tuple(np.int32(c + 0.08 * fw * u_par + 0.05 * fh * u_perp)), 1.0, max(2, int(0.012 * fw)), cv2.LINE_AA)
        elif 'right cheek' in scar:
            c = geom['r_eye'][4] + 0.14 * fh * u_perp + 0.04 * fw * u_par
            cv2.line(scar_mask, tuple(np.int32(c - 0.08 * fw * u_par + 0.04 * fh * u_perp)), tuple(np.int32(c + 0.07 * fw * u_par)), 1.0, max(2, int(0.012 * fw)), cv2.LINE_AA)
        elif 'forehead' in scar:
            c = geom['mid_brow'] - 0.16 * fh * u_perp + 0.10 * fw * u_par
            cv2.line(scar_mask, tuple(np.int32(c - 0.05 * fw * u_par - 0.04 * fh * u_perp)), tuple(np.int32(c + 0.05 * fw * u_par + 0.04 * fh * u_perp)), 1.0, max(2, int(0.012 * fw)), cv2.LINE_AA)
        elif 'eyebrow' in scar:
            c = geom['r_brow'][2]
            cv2.line(scar_mask, tuple(np.int32(c - 0.02 * fw * u_par - 0.03 * fh * u_perp)), tuple(np.int32(c + 0.02 * fw * u_par + 0.04 * fh * u_perp)), 1.0, max(2, int(0.014 * fw)), cv2.LINE_AA)
        elif 'chin' in scar:
            c = geom['chin_tip'] - 0.04 * fh * u_perp
            cv2.line(scar_mask, tuple(np.int32(c - 0.05 * fw * u_par)), tuple(np.int32(c + 0.05 * fw * u_par)), 1.0, max(2, int(0.012 * fw)), cv2.LINE_AA)
        sm = cv2.GaussianBlur(scar_mask, (5, 5), 1.1)[:, :, np.newaxis]
        scar_tint = np.array([150.0, 152.0, 178.0], dtype=np.float32)
        out = out * (1.0 - sm * 0.58) + scar_tint * (sm * 0.58)

    # 3. Moles
    mole = str(cfg.get('moles', '')).strip().lower()
    if _is_active(mole):
        mole_pt = None
        if 'left cheek' in mole:
            mole_pt = geom['l_eye'][4] + 0.14 * fh * u_perp - 0.02 * fw * u_par
        elif 'right cheek' in mole:
            mole_pt = geom['r_eye'][4] + 0.14 * fh * u_perp + 0.02 * fw * u_par
        elif 'above lip' in mole:
            mole_pt = geom['mouth_R'] - 0.02 * fw * u_par - 0.025 * fh * u_perp
        elif 'forehead' in mole:
            mole_pt = geom['mid_brow'] - 0.17 * fh * u_perp - 0.12 * fw * u_par
        elif 'chin' in mole:
            mole_pt = geom['chin_tip'] - 0.055 * fh * u_perp + 0.04 * fw * u_par
        if mole_pt is not None:
            mm = np.zeros((h, w), dtype=np.float32)
            cv2.circle(mm, (int(mole_pt[0]), int(mole_pt[1])), max(2, int(0.012 * fw)), 1.0, -1, cv2.LINE_AA)
            mm = cv2.GaussianBlur(mm, (3, 3), 0.7)[:, :, np.newaxis]
            out = out * (1.0 - mm * 0.78) + np.array([28.0, 32.0, 44.0], dtype=np.float32) * (mm * 0.78)

    # 4. Birthmarks
    bm = str(cfg.get('birthmarks', '')).strip().lower()
    if _is_active(bm):
        b_pt = None
        if 'left cheek' in bm:
            b_pt = geom['l_eye'][4] + 0.16 * fh * u_perp - 0.06 * fw * u_par
        elif 'right cheek' in bm:
            b_pt = geom['r_eye'][4] + 0.16 * fh * u_perp + 0.06 * fw * u_par
        elif 'forehead' in bm:
            b_pt = geom['mid_brow'] - 0.15 * fh * u_perp + 0.14 * fw * u_par
        if b_pt is not None:
            b_mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(b_mask, (int(b_pt[0]), int(b_pt[1])), (int(0.06 * fw), int(0.035 * fh)), 18, 0, 360, 1.0, -1)
            b_mask = cv2.GaussianBlur(b_mask, (11, 11), 3.0)[:, :, np.newaxis]
            b_col = np.array([72.0, 74.0, 108.0], dtype=np.float32)
            out = out * (1.0 - b_mask * 0.36) + b_col * (b_mask * 0.36)

    # 5. Tattoos (Neck / Temple / Cheek)
    tat = str(cfg.get('tattoos', '')).strip().lower()
    if _is_active(tat):
        t_pt = None
        if 'neck' in tat:
            t_pt = geom['chin'][12] + 0.14 * fh * u_perp
        elif 'temple' in tat:
            t_pt = geom['temple_L'] + 0.02 * fh * u_perp + 0.04 * fw * u_par
        elif 'cheek' in tat:
            t_pt = geom['r_eye'][4] + 0.15 * fh * u_perp + 0.05 * fw * u_par
        if t_pt is not None:
            tm = np.zeros((h, w), dtype=np.float32)
            r_tat = max(6, int(0.048 * fw))
            pts_star = []
            for k in range(5):
                a1 = np.radians(k * 72 - 90)
                a2 = np.radians(k * 72 + 36 - 90)
                pts_star.append([int(t_pt[0] + r_tat * np.cos(a1)), int(t_pt[1] + r_tat * np.sin(a1))])
                pts_star.append([int(t_pt[0] + 0.42 * r_tat * np.cos(a2)), int(t_pt[1] + 0.42 * r_tat * np.sin(a2))])
            cv2.polylines(tm, [np.array(pts_star, dtype=np.int32)], True, 1.0, max(1, int(0.008 * fw)), cv2.LINE_AA)
            cv2.circle(tm, (int(t_pt[0]), int(t_pt[1])), int(r_tat * 0.85), 0.7, max(1, int(0.006 * fw)), cv2.LINE_AA)
            tm = cv2.GaussianBlur(tm, (3, 3), 0.6)[:, :, np.newaxis]
            ink = np.array([72.0, 58.0, 44.0], dtype=np.float32)
            out = out * (1.0 - tm * 0.65) + ink * (tm * 0.65)

    return np.clip(out, 0, 255).astype(np.uint8)


# -------------------------------------------------------------------------
# STAGE 11: CONFIGURATION PARSING
# -------------------------------------------------------------------------

def parse_and_validate_config(config_dict=None):
    """
    Validates user appearance settings against supported options and canonical aliases.
    Supports user-friendly labels:
      - Hair: Short hair, Long hair, Straight hair, Curly hair, Wavy hair, Bald
      - Facial Hair: Clean-shaven, Light stubble, Moustache, Full beard
      - Age Appearance: Younger appearance, Similar age appearance, Older appearance
      - Glasses: With glasses, Without glasses
    """
    cfg = DEFAULT_APPEARANCE_CONFIG.copy()
    if not config_dict:
        return cfg

    # Hair style mapping
    hair = config_dict.get('hair_style') or config_dict.get('hair')
    if hair:
        h_str = str(hair).strip()
        h_map = {
            'short hair': 'Short',
            'short': 'Short',
            'long hair': 'Long',
            'long': 'Long',
            'straight hair': 'Straight',
            'straight': 'Straight',
            'curly hair': 'Curly',
            'curly': 'Curly',
            'wavy hair': 'Wavy',
            'wavy': 'Wavy',
            'bald': 'Bald',
            'keep original': 'Keep Original'
        }
        if h_str in SUPPORTED_HAIR_STYLES:
            cfg['hair_style'] = h_str
        elif h_str.lower() in h_map:
            cfg['hair_style'] = h_map[h_str.lower()]

    # Facial hair mapping
    fh = config_dict.get('facial_hair')
    if fh:
        fh_str = str(fh).strip()
        fh_map = {
            'clean-shaven': 'Clean Shaven',
            'clean shaven': 'Clean Shaven',
            'clean_shaven': 'Clean Shaven',
            'light stubble': 'Light Stubble',
            'light_stubble': 'Light Stubble',
            'stubble': 'Light Stubble',
            'heavy stubble': 'Heavy Stubble',
            'heavy_stubble': 'Heavy Stubble',
            'moustache': 'Moustache',
            'mustache': 'Moustache',
            'full beard': 'Full Beard',
            'full_beard': 'Full Beard',
            'beard': 'Full Beard',
            'beard + moustache': 'Beard + Moustache',
            'keep original': 'Keep Original'
        }
        if fh_str in SUPPORTED_FACIAL_HAIR:
            cfg['facial_hair'] = fh_str
        elif fh_str.lower() in fh_map:
            cfg['facial_hair'] = fh_map[fh_str.lower()]

    # Current age input
    try:
        cur_age = int(config_dict.get('current_age', 30))
        cfg['current_age'] = max(10, min(90, cur_age))
    except (ValueError, TypeError):
        cfg['current_age'] = 30

    # Age delta / Age appearance mapping
    raw_age = config_dict.get('age_appearance') or config_dict.get('age_delta')
    if raw_age is not None:
        age_str = str(raw_age).strip().lower()
        if age_str in ('younger appearance', 'younger', 'young'):
            cfg['age_delta'] = -15
        elif age_str in ('similar age appearance', 'similar', 'same', 'current', 'middle'):
            cfg['age_delta'] = 0
        elif age_str in ('older appearance', 'older', 'old', 'aged', 'mature'):
            cfg['age_delta'] = 15
        else:
            try:
                age_val = int(raw_age)
                closest_age = min(VALID_AGE_DELTAS, key=lambda x: abs(x - age_val))
                cfg['age_delta'] = closest_age
            except (ValueError, TypeError):
                cfg['age_delta'] = 0
    else:
        cfg['age_delta'] = 0

    cfg['target_age'] = max(10, min(90, cfg['current_age'] + cfg['age_delta']))

    # Glasses mapping (accepts spectacles from Section H or legacy glasses key)
    raw_glasses = config_dict.get('spectacles') or config_dict.get('glasses') or config_dict.get('eyewear')
    if raw_glasses is not None:
        g_str = str(raw_glasses).strip()
        g_low = g_str.lower()
        if g_low in ('keep original', 'without_glasses', 'without glasses', 'none', 'false', '0', ''):
            cfg['glasses'] = 'without_glasses'
            cfg['spectacles'] = g_str if g_low == 'keep original' else 'without_glasses'
        elif 'wire' in g_low:
            cfg['glasses'] = 'Thin Wireframe Glasses'
            cfg['spectacles'] = 'Thin Wireframe Glasses'
        elif 'sunglass' in g_low or 'tint' in g_low:
            cfg['glasses'] = 'Sunglasses / Tinted'
            cfg['spectacles'] = 'Sunglasses / Tinted'
        elif 'acetate' in g_low or 'dark' in g_low:
            cfg['glasses'] = 'Dark Acetate Glasses'
            cfg['spectacles'] = 'Dark Acetate Glasses'
        elif g_low in ('with glasses', 'with_glasses', 'glasses', 'yes', 'true', '1'):
            cfg['glasses'] = 'with_glasses'
            cfg['spectacles'] = 'with_glasses'
        else:
            cfg['glasses'] = 'without_glasses'
            cfg['spectacles'] = 'Keep Original'
    else:
        cfg['glasses'] = 'without_glasses'

    # Headwear mapping
    hw = config_dict.get('headwear')
    if hw in SUPPORTED_HEADWEAR:
        cfg['headwear'] = hw
    else:
        cfg['headwear'] = 'None'

    # Direct string pass-through for extended Sections A-H visual parameters
    ext_keys = (
        'gender', 'skin_tone', 'complexion',
        'face_shape', 'forehead_shape', 'jawline', 'chin_shape', 'cheek_structure', 'cheekbones',
        'eye_shape', 'eye_color', 'eye_size', 'eye_spacing', 'eyebrow_shape', 'eyebrow_thickness', 'eyebrow_color', 'eyelashes',
        'nose_shape', 'nose_length', 'nose_width', 'nose_bridge', 'nostril_shape',
        'lip_shape', 'lip_thickness', 'mouth_width', 'upper_lip', 'lower_lip',
        'hair_color', 'hair_length', 'hair_texture', 'hairline', 'baldness',
        'beard', 'beard_style', 'moustache', 'moustache_style', 'sideburns',
        'ear_shape', 'ear_size', 'scars', 'moles', 'birthmarks', 'tattoos', 'wrinkles'
    )
    for k in ext_keys:
        v = config_dict.get(k) or config_dict.get(f'phys_{k}')
        if v is not None and str(v).strip() != '':
            cfg[k] = str(v).strip()

    # Map Section G structured beard/moustache controls into canonical facial_hair if facial_hair is not explicitly set
    if not config_dict.get('facial_hair'):
        b_flag = str(cfg.get('beard', '')).strip().lower()
        b_sty = str(cfg.get('beard_style', '')).strip()
        m_flag = str(cfg.get('moustache', '')).strip().lower()
        m_sty = str(cfg.get('moustache_style', '')).strip().lower()
        if b_flag == 'no' and m_flag == 'no':
            cfg['facial_hair'] = 'Clean Shaven'
        elif b_sty in SUPPORTED_FACIAL_HAIR:
            cfg['facial_hair'] = b_sty
        elif b_sty.lower() == 'goatee':
            cfg['facial_hair'] = 'Moustache' if m_flag == 'yes' else 'Clean Shaven'
        elif b_flag == 'yes' and m_flag == 'yes':
            cfg['facial_hair'] = 'Beard + Moustache'
        elif b_flag == 'yes':
            cfg['facial_hair'] = 'Full Beard'
        elif m_flag == 'yes' or _is_active(m_sty):
            cfg['facial_hair'] = 'Moustache'

    # Map baldness == Completely Bald into Bald hairstyle cleanly
    if str(cfg.get('baldness', '')).strip().lower() == 'completely bald' and cfg['hair_style'] == 'Keep Original':
        cfg['hair_style'] = 'Bald'

    # Respect modified_sections whitelist if caller explicitly enabled section-scoped editing
    mod_secs = config_dict.get('modified_sections')
    if mod_secs is not None:
        allowed_secs = {str(s).strip().upper() for s in mod_secs}
        cfg['modified_sections'] = sorted(allowed_secs)
        section_fields = {
            'A': {'gender': 'Keep Original', 'skin_tone': 'Keep Original', 'complexion': 'Keep Original', 'age_delta': 0},
            'B': {'face_shape': 'Keep Original', 'forehead_shape': 'Keep Original', 'jawline': 'Keep Original', 'chin_shape': 'Keep Original', 'cheek_structure': 'Keep Original', 'cheekbones': 'Keep Original'},
            'C': {'eye_shape': 'Keep Original', 'eye_color': 'Keep Original', 'eye_size': 'Keep Original', 'eye_spacing': 'Keep Original', 'eyebrow_shape': 'Keep Original', 'eyebrow_thickness': 'Keep Original', 'eyebrow_color': 'Keep Original', 'eyelashes': 'Keep Original'},
            'D': {'nose_shape': 'Keep Original', 'nose_length': 'Keep Original', 'nose_width': 'Keep Original', 'nose_bridge': 'Keep Original', 'nostril_shape': 'Keep Original'},
            'E': {'lip_shape': 'Keep Original', 'lip_thickness': 'Keep Original', 'mouth_width': 'Keep Original', 'upper_lip': 'Keep Original', 'lower_lip': 'Keep Original'},
            'F': {'hair_style': 'Keep Original', 'hair_color': 'Keep Original', 'hair_length': 'Keep Original', 'hair_texture': 'Keep Original', 'hairline': 'Keep Original', 'baldness': 'Keep Original'},
            'G': {'facial_hair': 'Keep Original', 'beard': 'Keep Original', 'beard_style': 'Keep Original', 'moustache': 'Keep Original', 'moustache_style': 'Keep Original', 'sideburns': 'Keep Original'},
            'H': {'ear_shape': 'Keep Original', 'ear_size': 'Keep Original', 'glasses': 'without_glasses', 'spectacles': 'Keep Original', 'headwear': 'None', 'scars': 'None', 'moles': 'None', 'birthmarks': 'None', 'tattoos': 'None', 'wrinkles': 'Keep Original'},
        }
        for sec, defaults in section_fields.items():
            if sec not in allowed_secs:
                for dk, dv in defaults.items():
                    cfg[dk] = dv
        cfg['target_age'] = max(10, min(90, cfg['current_age'] + cfg['age_delta']))

    return cfg


def format_age_label(age_delta, current_age=25):
    target_age = max(10, min(90, current_age + age_delta))
    if age_delta == 0:
        return f"Current Age (~{current_age} yrs)"
    elif age_delta > 0:
        return f"+{age_delta} Yrs (Approx. target age: ~{target_age} yrs)"
    else:
        return f"{age_delta} Yrs (Approx. target age: ~{target_age} yrs)"


# -------------------------------------------------------------------------
# STAGE 12: SINGLE APPEARANCE SYNTHESIS PIPELINE
# -------------------------------------------------------------------------

def generate_single_appearance_variation(base_bgr, geom, config):
    """
    Phase 4.4: Synthesizes exactly one appearance variation matching user configuration.
    Anatomical region pipeline:
      1. Anatomical region map generation (BiSeNet 19-class parser + landmark guidance)
      2. Original beard suppression (Clean Shave if requested)
      3. Original hair suppression into background plate (using authoritative hair mask)
      4. Learned face re-aging (FRAN ONNX with procedural fallback)
      5. Hairstyle / Bald scalp synthesis
      6. Facial hair synthesis (strictly preserving lips)
      7. Headwear (seated on cranial vault)
      8. Final lighting and texture harmonization
    """
    skin_bgr, bg_bgr = get_color_palette(base_bgr, geom)

    hair_style = config.get('hair_style', 'Keep Original')
    facial_hair = config.get('facial_hair', 'Clean Shaven')
    current_age = int(config.get('current_age', 25))
    age_delta = int(config.get('age_delta', 0))
    headwear = config.get('headwear', 'None')

    # Step 1: Coherent Landmark Structure Morph (Sections B, C-shape, D, E, Gender, Ears)
    canvas = _apply_landmark_structure_morph(base_bgr.copy(), geom, config)

    # Re-extract geometry on morphed landmarks if geometry shifted substantially
    morph_geom = geom
    if canvas is not base_bgr:
        try:
            g2 = extract_face_geometry(canvas)
            if g2 is not None:
                morph_geom = g2
        except Exception:
            morph_geom = geom

    # Step 2: Explicit 18-region anatomical segmentation map (BiSeNet parser + landmark geometry)
    regions = build_anatomical_region_map(canvas, morph_geom)

    # Step 3: Clean Shaven: remove beard and moustache if present
    canvas = clean_shave_beard_if_needed(canvas, morph_geom, facial_hair, skin_bgr, regions=regions)

    # Step 4: Suppress original hair cleanly into background plate using authoritative hair mask
    canvas = suppress_original_hair(canvas, morph_geom, hair_style, headwear, bg_bgr, skin_bgr=skin_bgr, regions=regions)

    # Step 5: Skin Tone & Complexion Synthesis (Section A)
    canvas = _apply_skin_and_complexion(canvas, morph_geom, regions, config)

    # Step 6: Learned Face Re-Aging (FRAN ONNX with procedural fallback)
    canvas = apply_age_adjustment(canvas, morph_geom, age_delta, regions=regions, current_age=current_age)

    # Step 7: Hairline, Baldness, Keep-Original Hair Dye / Texture & Selected Hairstyle
    canvas = _apply_hairline_and_baldness(canvas, morph_geom, regions, config, skin_bgr, bg_bgr)
    is_cap = (headwear in ['Cap', 'Turban'])
    if hair_style == 'Bald' or str(config.get('baldness', '')).strip().lower() == 'completely bald':
        canvas = render_bald_appearance(canvas, morph_geom, skin_bgr, bg_bgr)
    else:
        canvas = render_selected_hairstyle(
            canvas, morph_geom, hair_style,
            is_cap_worn=is_cap,
            hair_color=config.get('hair_color', 'Keep Original'),
            hair_length=config.get('hair_length', 'Keep Original'),
            hair_texture=config.get('hair_texture', 'Keep Original')
        )

    # Step 8: Ocular (Iris Colour, Brow Thickness/Colour, Eyelashes)
    canvas = _apply_ocular_and_brow_pigment(canvas, morph_geom, regions, config)

    # Step 9: Facial hair (Standard + Goatee / Sideburns / Moustache styles)
    canvas = render_selected_facial_hair(canvas, morph_geom, facial_hair, regions=regions)
    canvas = _apply_facial_hair_extended(canvas, morph_geom, regions, config)

    # Step 10: Dermal markings (Wrinkles, Scars, Moles, Birthmarks, Tattoos)
    canvas = _apply_dermal_features(canvas, morph_geom, regions, config)

    # Step 11: Headwear
    canvas = render_selected_headwear(canvas, morph_geom, headwear, regions=regions)

    # Step 12: Glasses / Eyewear
    glasses = config.get('glasses', 'without_glasses')
    canvas = render_selected_glasses(canvas, morph_geom, glasses)

    return canvas


# -------------------------------------------------------------------------
# STAGE 13: MAIN GENERATOR ENTRY POINT (PHASE 4.2 SINGLE OUTPUT ONLY)
# -------------------------------------------------------------------------

def validate_variation_quality(original_bgr, generated_bgr, expected_cfg=None, min_mae=0.8):
    """
    Validates that a generated appearance variation:
      1. Is a valid, decodable, non-empty 3-channel image.
      2. Exhibits meaningful visual difference from the source image (MAE and changed pixels).
      3. Preserves canvas geometry.
    Returns (is_valid: bool, metrics: dict, message: str)
    """
    if generated_bgr is None or not isinstance(generated_bgr, np.ndarray):
        return False, {}, "Generated image array is invalid or empty."

    if len(generated_bgr.shape) != 3 or generated_bgr.shape[0] < 50 or generated_bgr.shape[1] < 50:
        return False, {}, "Generated image has invalid canvas dimensions."

    orig_h, orig_w = original_bgr.shape[:2]
    gen_h, gen_w = generated_bgr.shape[:2]

    if (orig_h, orig_w) != (gen_h, gen_w):
        comp_orig = cv2.resize(original_bgr, (gen_w, gen_h))
    else:
        comp_orig = original_bgr

    diff = np.abs(comp_orig.astype(float) - generated_bgr.astype(float))
    mae = float(np.mean(diff))
    changed_pixels_pct = float(np.sum(diff > 12.0) / (diff.shape[0] * diff.shape[1]) * 100.0)

    metrics = {
        'mae': round(mae, 2),
        'changed_pixels_pct': round(changed_pixels_pct, 2),
        'dimensions': [gen_w, gen_h]
    }

    all_original = expected_cfg and (
        expected_cfg.get('hair_style') == 'Keep Original' and
        expected_cfg.get('facial_hair') == 'Keep Original' and
        expected_cfg.get('age_delta', 0) == 0 and
        expected_cfg.get('glasses') == 'without_glasses' and
        expected_cfg.get('headwear') == 'None'
    )

    if not all_original:
        if mae < min_mae and changed_pixels_pct < 0.2:
            return False, metrics, f"Output image is virtually identical to input (MAE={mae:.2f}, changed={changed_pixels_pct:.2f}%). Variation did not produce meaningful feature changes."

    return True, metrics, "Variation successfully validated."


def generate_multi_appearance_variations(
    base_face_path,
    output_dir=None,
    custom_settings=None,
    count=5,
    session_id=None
):
    """
    Generates 4-5 distinct, validated appearance variations based on user selected features.
    """
    start_time = time.perf_counter()

    if output_dir is None:
        if session_id:
            output_dir = os.path.join(os.path.dirname(__file__), 'static', 'generated_variations', f'session_{session_id}')
        else:
            output_dir = os.path.join(os.path.dirname(__file__), 'static', 'generated_variations', 'session_default')

    os.makedirs(output_dir, exist_ok=True)

    base_bgr = load_and_standardize_image(base_face_path)
    h, w = base_bgr.shape[:2]

    geom = extract_face_geometry(base_bgr)
    if geom is None:
        raise ValueError("No face detected in base image. Please upload a clear frontal face photograph.")

    primary_cfg = parse_and_validate_config(custom_settings)
    uid = uuid.uuid4().hex[:8]
    base_fname = os.path.basename(base_face_path) if isinstance(base_face_path, str) else "input_face.png"

    user_hair = primary_cfg['hair_style']
    user_fh = primary_cfg['facial_hair']
    user_age_delta = primary_cfg['age_delta']
    user_glasses = primary_cfg['glasses']
    cur_age = primary_cfg['current_age']

    # Build variations strictly respecting user-selected modifiable sections (when provided)
    mod_secs = set(primary_cfg.get('modified_sections') or []) if primary_cfg.get('modified_sections') is not None else None
    target_count = max(1, min(6, int(count or 4)))

    # 1. Primary Selection (Exact user configuration)
    cfg1 = primary_cfg.copy()
    label1 = "PRIMARY SELECTED VARIATION"
    desc1 = f"{cfg1['hair_style']} hair, {cfg1['facial_hair']}, {format_age_label(cfg1['age_delta'], cur_age)}, {cfg1.get('spectacles') if cfg1['glasses'] != 'without_glasses' else 'Without glasses'}"

    candidate_pool = []

    # Candidate A: Age progression (only if unrestricted or Section A active)
    if mod_secs is None or 'A' in mod_secs:
        c_age = primary_cfg.copy()
        prog_age = 20 if user_age_delta >= 10 else (-20 if user_age_delta <= -10 else 15)
        if prog_age == user_age_delta:
            prog_age = 10
        c_age['age_delta'] = prog_age
        c_age['target_age'] = max(10, min(90, cur_age + prog_age))
        candidate_pool.append((c_age, "AGE PROGRESSION VARIANT", f"Maturity progression ({format_age_label(prog_age, cur_age)}), {c_age['hair_style']} hair, {c_age['facial_hair']}"))

    # Candidate B: Facial Grooming (only if unrestricted or Section G active)
    if mod_secs is None or 'G' in mod_secs:
        c_fh = primary_cfg.copy()
        grooming_alts = {
            'Full Beard': 'Moustache',
            'Clean Shaven': 'Light Stubble',
            'Light Stubble': 'Full Beard',
            'Moustache': 'Full Beard',
            'Beard + Moustache': 'Light Stubble',
            'Heavy Stubble': 'Clean Shaven',
            'Keep Original': 'Full Beard'
        }
        alt_fh = grooming_alts.get(user_fh, 'Light Stubble')
        c_fh['facial_hair'] = alt_fh
        candidate_pool.append((c_fh, "FACIAL GROOMING VARIANT", f"{alt_fh} grooming, {c_fh['hair_style']} hair, {format_age_label(c_fh['age_delta'], cur_age)}"))

    # Candidate C: Hairstyle / Color (only if unrestricted or Section F active)
    if mod_secs is None or 'F' in mod_secs:
        c_hair = primary_cfg.copy()
        hair_alts = {
            'Curly': 'Wavy',
            'Bald': 'Short',
            'Long': 'Wavy',
            'Short': 'Straight',
            'Straight': 'Short',
            'Wavy': 'Curly',
            'Keep Original': 'Short'
        }
        alt_hair = hair_alts.get(user_hair, 'Short')
        c_hair['hair_style'] = alt_hair
        candidate_pool.append((c_hair, "HAIRSTYLE ALTERNATIVE", f"{alt_hair} hairstyle, {c_hair['facial_hair']}, {format_age_label(c_hair['age_delta'], cur_age)}"))

    # Candidate D: Eyewear / Feature Disguise (only if unrestricted or Section H active)
    if mod_secs is None or 'H' in mod_secs:
        c_glass = primary_cfg.copy()
        alt_glasses = 'without_glasses' if user_glasses != 'without_glasses' else 'Dark Acetate Glasses'
        c_glass['glasses'] = alt_glasses
        c_glass['spectacles'] = alt_glasses
        candidate_pool.append((c_glass, "EYEWEAR / DISGUISE VARIANT", f"{'Without glasses' if alt_glasses == 'without_glasses' else alt_glasses}, {c_glass['hair_style']} hair, {c_glass['facial_hair']}"))

    # Candidate E: Facial Structure / Nasal / Lip / Brow / Complexion subtle variants within active sections
    active_alt_idx = 0
    while len(candidate_pool) < max(0, target_count - 1):
        c_extra = primary_cfg.copy()
        active_alt_idx += 1
        if mod_secs is None or 'A' in mod_secs:
            c_extra['age_delta'] = -10 if active_alt_idx % 2 == 1 else 10
            c_extra['target_age'] = max(10, min(90, cur_age + c_extra['age_delta']))
            lbl_e = "AGE APPEARANCE COMPARE"
        elif 'F' in mod_secs:
            alt_cols = ['Dark Brown', 'Grey / White', 'Salt & Pepper', 'Jet Black']
            c_extra['hair_color'] = alt_cols[active_alt_idx % len(alt_cols)]
            lbl_e = f"HAIR PIGMENT ({c_extra['hair_color'].upper()})"
        elif 'G' in mod_secs:
            alt_fhs = ['Clean Shaven', 'Light Stubble', 'Heavy Stubble', 'Full Beard']
            c_extra['facial_hair'] = alt_fhs[active_alt_idx % len(alt_fhs)]
            lbl_e = f"GROOMING ({c_extra['facial_hair'].upper()})"
        elif 'C' in mod_secs:
            alt_eyes = ['Dark Brown', 'Blue', 'Green', 'Light Brown / Hazel']
            c_extra['eye_color'] = alt_eyes[active_alt_idx % len(alt_eyes)]
            lbl_e = f"OCULAR VARIANT ({c_extra['eye_color'].upper()})"
        elif 'B' in mod_secs:
            alt_jaws = ['Soft / Rounded', 'Defined / Angular', 'Narrow / Tapered', 'Wide / Strong']
            c_extra['jawline'] = alt_jaws[active_alt_idx % len(alt_jaws)]
            lbl_e = "CRANIAL CONTOUR COMPARE"
        elif 'D' in mod_secs:
            alt_noses = ['Straight', 'Narrow', 'Wide', 'Button / Upturned']
            c_extra['nose_shape'] = alt_noses[active_alt_idx % len(alt_noses)]
            lbl_e = "NASAL MORPH COMPARE"
        elif 'E' in mod_secs:
            alt_lips = ['Thin', 'Medium', 'Full / Thick']
            c_extra['lip_thickness'] = alt_lips[active_alt_idx % len(alt_lips)]
            lbl_e = "ORAL MORPH COMPARE"
        else:
            alt_glasses_cycle = ['Thin Wireframe Glasses', 'Dark Acetate Glasses', 'Sunglasses / Tinted', 'without_glasses']
            g_pick = alt_glasses_cycle[active_alt_idx % len(alt_glasses_cycle)]
            c_extra['glasses'] = g_pick
            c_extra['spectacles'] = g_pick
            lbl_e = "ADDITIONAL DISGUISE COMPARE"
        desc_e = f"Variant #{active_alt_idx + 1}: {c_extra['hair_style']} hair, {c_extra['facial_hair']}, {format_age_label(c_extra['age_delta'], cur_age)}"
        candidate_pool.append((c_extra, lbl_e, desc_e))

    configs = [(cfg1, label1, desc1, True)]
    for c_cand, l_cand, d_cand in candidate_pool[:target_count - 1]:
        configs.append((c_cand, l_cand, d_cand, False))

    variations = []
    generated_imgs = []

    for idx, (c, lbl, desc, is_prim) in enumerate(configs, 1):
        var_fname = f"variation_{idx}_{uid}.png"
        var_path = os.path.join(output_dir, var_fname)

        var_img = generate_single_appearance_variation(base_bgr, geom, c)
        is_valid, metrics, v_msg = validate_variation_quality(base_bgr, var_img, c, min_mae=0.6)

        cv2.imwrite(var_path, var_img)
        generated_imgs.append(var_img)

        # Build relative url from output_dir
        rel_dir = os.path.basename(output_dir)
        parent_dir = os.path.basename(os.path.dirname(output_dir))
        if parent_dir == 'generated_variations':
            rel_url = f"/static/generated_variations/{rel_dir}/{var_fname}"
        else:
            rel_url = f"/static/generated_variations/{rel_dir}/{var_fname}"

        entry = {
            'variation_id': f"var_{idx}_{uid}",
            'variation_number': idx,
            'is_primary': is_prim,
            'filename': var_fname,
            'filepath': var_path,
            'file_path': var_path,
            'label': lbl,
            'description': desc,
            'hair': c['hair_style'],
            'facial_hair': c['facial_hair'],
            'current_age': c['current_age'],
            'target_age': c['target_age'],
            'age_delta': c['age_delta'],
            'age': format_age_label(c['age_delta'], c['current_age']),
            'glasses': 'With glasses' if c['glasses'] == 'with_glasses' else 'Without glasses',
            'headwear': c['headwear'],
            'summary': desc,
            'metrics': metrics,
            'is_validated': is_valid,
            'url': rel_url
        }
        variations.append(entry)

    elapsed = round(time.perf_counter() - start_time, 2)

    return {
        'success': True,
        'batch_id': uid,
        'base_face_filename': base_fname,
        'primary_variation': variations[0],
        'variations': variations,
        'total_variations': len(variations),
        'processing_time': elapsed,
        'dimensions': [w, h],
        'landmarks_used': True
    }


def generate_face_variations(
    base_face_path,
    output_dir=None,
    custom_settings=None,
    count=1,
    include_suggestions=False,
    session_id=None,
    **kwargs
):
    """
    Main entry point for generating appearance variations.
    If count > 1 or include_suggestions is True, produces multi-appearance variation gallery.
    Otherwise produces exactly one primary variation.
    """
    if count > 1 or include_suggestions:
        return generate_multi_appearance_variations(
            base_face_path,
            output_dir=output_dir,
            custom_settings=custom_settings,
            count=count,
            session_id=session_id
        )
    start_time = time.perf_counter()

    if isinstance(output_dir, dict):
        if custom_settings is None:
            custom_settings = output_dir
        if session_id:
            output_dir = os.path.join(os.path.dirname(__file__), 'static', 'generated_variations', f'session_{session_id}')
        else:
            output_dir = os.path.join(os.path.dirname(__file__), 'static', 'generated_variations', 'session_default')
    elif output_dir is None:
        if session_id:
            output_dir = os.path.join(os.path.dirname(__file__), 'static', 'generated_variations', f'session_{session_id}')
        else:
            output_dir = os.path.join(os.path.dirname(__file__), 'static', 'generated_variations', 'session_default')

    os.makedirs(output_dir, exist_ok=True)

    base_bgr = load_and_standardize_image(base_face_path)
    h, w = base_bgr.shape[:2]

    # Detect landmarks & extract geometry
    geom = extract_face_geometry(base_bgr)
    if geom is None:
        raise ValueError("No face detected in base image. Please upload a clear frontal face photograph.")

    # Parse primary configuration
    primary_cfg = parse_and_validate_config(custom_settings)

    uid = uuid.uuid4().hex[:8]

    # Exactly ONE Primary Variation
    primary_filename = f"variation_primary_{uid}.png"
    primary_filepath = os.path.join(output_dir, primary_filename)
    primary_img = generate_single_appearance_variation(base_bgr, geom, primary_cfg)
    cv2.imwrite(primary_filepath, primary_img)

    base_fname = os.path.basename(base_face_path) if isinstance(base_face_path, str) else "input_face.png"

    is_valid, metrics, _ = validate_variation_quality(base_bgr, primary_img, primary_cfg, min_mae=0.6)
    rel_dir = os.path.basename(output_dir)

    primary_entry = {
        'variation_id': f"primary_{uid}",
        'variation_number': 1,
        'is_primary': True,
        'filename': primary_filename,
        'filepath': primary_filepath,
        'file_path': primary_filepath,
        'label': 'PRIMARY SELECTED VARIATION',
        'description': f"{primary_cfg['hair_style']} hair, {primary_cfg['facial_hair']}, {format_age_label(primary_cfg['age_delta'], primary_cfg['current_age'])}, {primary_cfg.get('spectacles') if primary_cfg['glasses'] != 'without_glasses' else 'Without glasses'}",
        'hair': primary_cfg['hair_style'],
        'facial_hair': primary_cfg['facial_hair'],
        'current_age': primary_cfg['current_age'],
        'target_age': primary_cfg['target_age'],
        'age_delta': primary_cfg['age_delta'],
        'age': format_age_label(primary_cfg['age_delta'], primary_cfg['current_age']),
        'glasses': primary_cfg.get('spectacles') if primary_cfg['glasses'] != 'without_glasses' else 'Without glasses',
        'headwear': primary_cfg['headwear'],
        'metrics': metrics,
        'is_validated': is_valid,
        'url': f"/static/generated_variations/{rel_dir}/{primary_filename}",
        'summary': f"{primary_cfg['hair_style']} Hair, {primary_cfg['facial_hair']}, {format_age_label(primary_cfg['age_delta'], primary_cfg['current_age'])}, {primary_cfg['headwear']}"
    }

    elapsed_time = round(time.perf_counter() - start_time, 3)

    return {
        'success': True,
        'batch_id': uid,
        'base_face_filename': base_fname,
        'primary_variation': primary_entry,
        'suggested_variations': [],
        'total_variations': 1,
        'variations': [primary_entry],
        'processing_time': elapsed_time,
        'dimensions': [w, h],
        'landmarks_used': True
    }


if __name__ == '__main__':
    import argparse

    default_image = os.path.join(os.path.dirname(__file__), 'static', 'person_db', 'trump.jpg')
    default_out = os.path.join(os.path.dirname(__file__), 'static', 'generated_variations', 'cli_demo')

    parser = argparse.ArgumentParser(
        description="ThirdEye Phase 4.2 - Face Variations Generator (CLI)"
    )
    parser.add_argument(
        '--image', type=str, default=default_image,
        help=f"Path to input face image (default: {default_image})"
    )
    parser.add_argument(
        '--hair', type=str, default='Curly', choices=SUPPORTED_HAIR_STYLES,
        help=f"Hair style option: {SUPPORTED_HAIR_STYLES} (default: Curly)"
    )
    parser.add_argument(
        '--beard', '--facial-hair', dest='facial_hair', type=str, default='Clean Shaven', choices=SUPPORTED_FACIAL_HAIR,
        help=f"Facial hair option: {SUPPORTED_FACIAL_HAIR} (default: Clean Shaven)"
    )
    parser.add_argument(
        '--age-delta', type=int, default=0, choices=VALID_AGE_DELTAS,
        help=f"Age delta in years: {VALID_AGE_DELTAS} (default: 0)"
    )
    parser.add_argument(
        '--headwear', type=str, default='None', choices=SUPPORTED_HEADWEAR,
        help=f"Headwear option: {SUPPORTED_HEADWEAR} (default: None)"
    )
    parser.add_argument(
        '--glasses', type=str, default='without_glasses', choices=SUPPORTED_GLASSES,
        help=f"Glasses option: {SUPPORTED_GLASSES} (default: without_glasses)"
    )
    parser.add_argument(
        '--output-dir', type=str, default=default_out,
        help=f"Directory to save generated variation image(s) (default: {default_out})"
    )
    parser.add_argument(
        '--count', type=int, default=1,
        help="Number of variations (1 for single primary, >1 for multi-gallery)"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("  ThirdEye — Face Variations Engine (Phase 4.2)")
    print("=" * 65)
    print(f"[*] Input image:       {args.image}")
    print(f"[*] Hair style:        {args.hair}")
    print(f"[*] Facial hair:       {args.facial_hair}")
    print(f"[*] Age delta:         {args.age_delta:+d} years")
    print(f"[*] Headwear:          {args.headwear}")
    print(f"[*] Glasses:           {args.glasses}")
    print(f"[*] Target count:      {args.count}")
    print(f"[*] Output directory:  {args.output_dir}")
    print("-" * 65)
    print("[*] Generating face variation(s)... Please wait.")

    cfg = {
        'hair_style': args.hair,
        'facial_hair': args.facial_hair,
        'age_delta': args.age_delta,
        'headwear': args.headwear,
        'glasses': args.glasses
    }

    try:
        result = generate_face_variations(
            base_face_path=args.image,
            output_dir=args.output_dir,
            custom_settings=cfg,
            count=args.count
        )

        print("\n[✓] Processing finished successfully!")
        print(f"[*] Processing time:   {result.get('processing_time')}s")
        print(f"[*] Total variations:  {result.get('total_variations')}")
        print("\nGenerated Artifacts:")
        for idx, var in enumerate(result.get('variations', []), start=1):
            fname = var.get('filename')
            fpath = os.path.join(args.output_dir, fname) if fname else "N/A"
            print(f"  [{idx}] {var.get('label', 'Variation')}:")
            print(f"      File:    {fpath}")
            print(f"      Summary: {var.get('summary')}")
        print("=" * 65)
    except Exception as exc:
        print(f"\n[!] Error during face variation generation: {exc}")
        import traceback
        traceback.print_exc()

