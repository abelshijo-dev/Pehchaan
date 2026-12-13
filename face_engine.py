"""
face_engine.py - Face Recognition Engine (Member 1)

Pipeline (all done by InsightFace "buffalo_l"):
  SCRFD detector -> 5 landmarks -> alignment -> ArcFace (ResNet50) -> 512-d embedding

Member 2 only needs:
    from face_engine import initialize_face_engine, process_image
    initialize_face_engine()          # once, at server startup
    result = process_image(image)     # per request; result is JSON-safe
"""
import os
import base64
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align

# --------------------------------------------------------------------------
# Quality thresholds (simple starting values - tune later if time permits)
# --------------------------------------------------------------------------
QUALITY_CONFIG = {
    "blur_low": 60.0,            # Laplacian variance below this -> LOW_QUALITY
    "blur_reject": 20.0,         # below this -> REJECTED
    "face_px_low": 60,           # smaller side of face box (pixels)
    "face_px_reject": 30,
    "dark_low": 60.0,            # mean gray level (0-255)
    "dark_reject": 35.0,
    "bright_low": 200.0,
    "bright_reject": 230.0,
    "overexp_ratio_low": 0.20,   # fraction of near-white pixels
    "overexp_ratio_reject": 0.40,
    "det_score_low": 0.60,       # detector confidence
}

EMBEDDING_DIM = 512
GOOD, LOW_QUALITY, REJECTED = "GOOD", "LOW_QUALITY", "REJECTED"

_app = None  # global engine, loaded once


# --------------------------------------------------------------------------
# Engine + image loading
# --------------------------------------------------------------------------
def initialize_face_engine(model_name="buffalo_l", det_size=(640, 640)):
    """Load the InsightFace models once (first ever run downloads ~280MB)."""
    global _app
    if _app is None:
        _app = FaceAnalysis(
            name=model_name,
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],  # skip unused models = faster
        )
        _app.prepare(ctx_id=-1, det_size=det_size)  # ctx_id=-1 -> CPU
    return _app


def load_image(source):
    """
    Accepts: file path (str), raw bytes (e.g. FastAPI upload), or NumPy BGR array.
    Returns: 3-channel BGR uint8 NumPy array. Raises ValueError if unusable.
    """
    if isinstance(source, np.ndarray):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise ValueError("Uploaded file is empty.")
        img = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(source, str):
        if not os.path.exists(source):
            raise ValueError(f"File not found: {source}")
        img = cv2.imread(source)
    else:
        raise ValueError("Unsupported input type. Use file path, bytes, or NumPy array.")

    if img is None or img.size == 0:
        raise ValueError("Image is empty or corrupted (could not be decoded).")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img)
    return img


# --------------------------------------------------------------------------
# Feature 1 + 2 + 5: detection (with landmarks), alignment
# --------------------------------------------------------------------------
def detect_faces(image):
    """
    Detect ALL faces. Returns list (sorted left to right) of dicts:
      {"bbox": [x1,y1,x2,y2], "det_score": float, "landmarks": [[x,y]]*5, "_raw": Face}
    Empty list if no face. "_raw" is internal (holds the embedding) and NOT JSON-safe.
    """
    app = initialize_face_engine()
    h, w = image.shape[:2]
    faces = []
    for f in sorted(app.get(image), key=lambda f: f.bbox[0]):
        x1, y1, x2, y2 = [int(v) for v in f.bbox]
        faces.append({
            "bbox": [max(0, x1), max(0, y1), min(w, x2), min(h, y2)],
            "det_score": float(f.det_score),
            "landmarks": f.kps.astype(float).tolist(),
            "_raw": f,
        })
    return faces


def get_aligned_face(image, face, size=112):
    """Return the 112x112 landmark-aligned face crop (what ArcFace actually sees)."""
    kps = np.array(face["landmarks"], dtype=np.float32)
    return face_align.norm_crop(image, landmark=kps, image_size=size)

def get_face_thumbnail_b64(image, face):
    """112x112 aligned face as a base64 JPEG string (~4KB), ready for <img src>."""
    ok, buf = cv2.imencode(".jpg", get_aligned_face(image, face))
    return base64.b64encode(buf).decode("ascii") if ok else None
# --------------------------------------------------------------------------
# Feature 3: quality assessment
# --------------------------------------------------------------------------
def assess_face_quality(image, face):
    """
    Returns {"status": GOOD|LOW_QUALITY|REJECTED, "warnings": [str], "metrics": {...}}
    """
    c = QUALITY_CONFIG
    x1, y1, x2, y2 = face["bbox"]
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return {"status": REJECTED, "warnings": ["Face region is empty."], "metrics": {}}

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    face_px = int(min(x2 - x1, y2 - y1))

    # Resize to a fixed size so the blur score is comparable between photos
    norm = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(norm, cv2.CV_64F).var())
    brightness = float(gray.mean())
    overexp = float((gray >= 250).mean())

    reject, low = [], []

    # Blur
    if blur < c["blur_reject"]:
        reject.append(f"Image is too blurry to use (sharpness {blur:.0f}).")
    elif blur < c["blur_low"]:
        low.append(f"Image is somewhat blurry (sharpness {blur:.0f}).")

    # Face size
    if face_px < c["face_px_reject"]:
        reject.append(f"Face is too small ({face_px}px). Move closer or use a higher-resolution photo.")
    elif face_px < c["face_px_low"]:
        low.append(f"Face is small ({face_px}px); matching may be less reliable.")

    # Lighting
    if brightness < c["dark_reject"]:
        reject.append("Photo is far too dark to identify the face.")
    elif brightness < c["dark_low"]:
        low.append("Poor lighting: face is quite dark.")

    # Exposure
    if overexp > c["overexp_ratio_reject"] or brightness > c["bright_reject"]:
        reject.append("Face is heavily overexposed (washed out).")
    elif overexp > c["overexp_ratio_low"] or brightness > c["bright_low"]:
        low.append("Face is overexposed (too bright / flash glare).")

    # Detector confidence
    if face["det_score"] < c["det_score_low"]:
        low.append(f"Face detection confidence is low ({face['det_score']:.2f}); face may be partial or occluded.")

    status = REJECTED if reject else (LOW_QUALITY if low else GOOD)
    return {
        "status": status,
        "warnings": reject + low,
        "metrics": {
            "blur_score": round(blur, 1),
            "face_size_px": face_px,
            "brightness": round(brightness, 1),
            "overexposed_ratio": round(overexp, 3),
            "det_score": round(face["det_score"], 3),
        },
    }


# --------------------------------------------------------------------------
# Feature 4: embedding
# --------------------------------------------------------------------------
def extract_face_embedding(image, face):
    """
    Returns the L2-normalized ArcFace embedding as a float32 NumPy array of shape (512,).
    Because it is normalized (length 1), cosine similarity == dot product.
    """
    raw = face.get("_raw")
    if raw is None:
        raise ValueError("face must come from detect_faces() (missing internal data).")
    emb = getattr(raw, "normed_embedding", None)
    if emb is None:
        emb = raw.embedding
        emb = emb / (np.linalg.norm(emb) + 1e-12)
    return np.asarray(emb, dtype=np.float32)


# --------------------------------------------------------------------------
# Feature 6: the one function Member 2 calls
# --------------------------------------------------------------------------
_RANK = {GOOD: 0, LOW_QUALITY: 1, REJECTED: 2}


def process_image(image, include_aligned=False):
    """
    image: file path (str) | raw bytes | NumPy BGR array
    Returns a JSON-safe dict:
    {
      "status": "SUCCESS" | "NO_FACE" | "ERROR",
      "message": str,
      "num_faces": int,
      "image_quality_status": "GOOD" | "LOW_QUALITY" | "REJECTED"   (best face in image),
      "warnings": [str],
      "embedding_dim": 512,
      "image_size": [width, height],
      "faces": [ {
          "face_id": int,
          "bbox": [x1,y1,x2,y2],
          "det_score": float,
          "landmarks": [[x,y] x5],
          "quality_status": str,
          "warnings": [str],
          "metrics": {...},
          "usable_for_matching": bool,      # False if REJECTED
          "embedding": [512 floats] | None  # None if REJECTED
          "thumbnail_b64": str | None,      # base64 JPEG string if usable, else None
      } ]
    }
    Never raises: errors are reported in "status"/"message".
    """
    base = {"status": "ERROR", "message": "", "num_faces": 0,
            "image_quality_status": REJECTED, "warnings": [],
            "embedding_dim": EMBEDDING_DIM, "image_size": None, "faces": []}
    try:
        img = load_image(image)
    except ValueError as e:
        base["message"] = str(e)
        base["warnings"] = [str(e)]
        return base

    try:
        h, w = img.shape[:2]
        base["image_size"] = [int(w), int(h)]
        faces = detect_faces(img)

        if not faces:
            base.update(status="NO_FACE", message="No face detected in the image.",
                        warnings=["No face detected. Upload a clear, front-facing photo."])
            return base

        out_faces, all_warnings, best = [], [], REJECTED
        for i, f in enumerate(faces):
            q = assess_face_quality(img, f)
            usable = q["status"] != REJECTED
            emb = extract_face_embedding(img, f).tolist() if usable else None
            entry = {
                "face_id": i,
                "bbox": [int(v) for v in f["bbox"]],
                "det_score": round(float(f["det_score"]), 4),
                "landmarks": [[round(x, 1), round(y, 1)] for x, y in f["landmarks"]],
                "quality_status": q["status"],
                "warnings": q["warnings"],
                "metrics": q["metrics"],
                "usable_for_matching": usable,
                "embedding": emb,"thumbnail_b64": get_face_thumbnail_b64(img, f) if usable else None,
            }
            if include_aligned:  # in-process use only (NumPy array, not JSON-safe)
                entry["aligned_face"] = get_aligned_face(img, f)
            out_faces.append(entry)
            prefix = f"Face #{i}: " if len(faces) > 1 else ""
            all_warnings += [prefix + wmsg for wmsg in q["warnings"]]
            if _RANK[q["status"]] < _RANK[best]:
                best = q["status"]

        base.update(status="SUCCESS", num_faces=len(out_faces), faces=out_faces,
                    image_quality_status=best, warnings=all_warnings,
                    message=f"{len(out_faces)} face(s) processed.")
        return base
    except Exception as e:  # last-resort safety net
        base.update(status="ERROR", message=f"Processing failed: {e}",
                    warnings=[f"Processing failed: {e}"])
        return base


# --------------------------------------------------------------------------
# Drawing helper (for demos / debugging)
# --------------------------------------------------------------------------
def draw_results(image, result):
    """Boxes coloured by quality: green=GOOD, orange=LOW_QUALITY, red=REJECTED."""
    colors = {GOOD: (0, 200, 0), LOW_QUALITY: (0, 165, 255), REJECTED: (0, 0, 255)}
    out = image.copy()
    for f in result["faces"]:
        x1, y1, x2, y2 = f["bbox"]
        col = colors[f["quality_status"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"#{f['face_id']} {f['quality_status']}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        for (px, py) in f["landmarks"]:
            cv2.circle(out, (int(px), int(py)), 3, (255, 0, 0), -1)
    return out
