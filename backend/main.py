import hashlib
import json
import os
import sys
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import database as db
from matching import EMBEDDING_DIM, to_vector, top_matches

# ---------- Config ----------
# DEMO threshold only. Must be calibrated/validated on real test data before real use.
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.40"))
DISCLAIMER = "Similarity scores are NOT proof of identity. All candidates require human verification."

# ---------- Member 1 integration ----------
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
PHOTO_DIR = pathlib.Path(__file__).resolve().parent / "photos"
sys.path.append(str(ROOT))
try:
    from face_engine import initialize_face_engine, process_image
    initialize_face_engine()
    DEV_MODE = False
    print("[OK] Member 1 face_engine loaded.")
except Exception as e:  # noqa
    DEV_MODE = True
    print(f"[WARN] face_engine not available ({e}). DEV_MODE: FAKE embeddings, plumbing tests only!")


def extract_embedding_from_image(data: bytes) -> np.ndarray:
    """Adapter for Member 1's process_image() output (confirmed format)."""
    if DEV_MODE:
        seed = int(hashlib.sha256(data).hexdigest(), 16) % (2**32)
        return np.random.default_rng(seed).normal(size=EMBEDDING_DIM).astype(np.float32)

    import cv2
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Uploaded file is not a valid image.")

    try:
        result = process_image(image)
    except Exception as e:
        raise HTTPException(500, f"Face engine failed: {e}")

    warnings = list(result.get("warnings") or [])
    faces = result.get("faces") or []

    if str(result.get("status", "")).upper() != "SUCCESS":
        raise HTTPException(422, {"error": result.get("message", "Image processing failed."),
                                  "warnings": warnings})
    if not faces:
        raise HTTPException(422, {"error": "No face detected in the image.", "warnings": warnings})

    usable = [f for f in faces if f.get("usable_for_matching")]
    if not usable:
        face_warnings = [w for f in faces for w in (f.get("warnings") or [])]
        raise HTTPException(422, {"error": "Face found but image quality is too low for matching.",
                                  "quality_status": result.get("image_quality_status"),
                                  "warnings": warnings + face_warnings})

    # If several faces, use the largest usable one
    best = max(usable, key=lambda f: (f.get("metrics") or {}).get("face_size_px", 0))
    try:
        return to_vector(best["embedding"])
    except (KeyError, ValueError) as e:
        raise HTTPException(422, f"Invalid embedding from face engine: {e}")

async def get_query_vector(photo: Optional[UploadFile], embedding: Optional[str]) -> np.ndarray:
    """Accept EITHER a photo OR a raw embedding (JSON list string)."""
    if embedding:
        try:
            return to_vector(json.loads(embedding))
        except json.JSONDecodeError:
            raise HTTPException(400, "Invalid JSON in 'embedding' field.")
        except ValueError as e:
            raise HTTPException(422, str(e))
    if photo is None:
        raise HTTPException(400, "Provide either 'photo' (image file) or 'embedding' (JSON list).")
    data = await photo.read()
    if not data:
        raise HTTPException(400, "Uploaded photo is empty.")
    return extract_embedding_from_image(data)


# ---------- App ----------
app = FastAPI(title="Disaster Missing Person Finder - Backend", version="0.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # hackathon only; restrict in real use
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    db.init_db()


@app.get("/health")
def health():
    return {"status": "ok", "dev_mode_fake_embeddings": DEV_MODE,
            "embedding_dim": EMBEDDING_DIM, "match_threshold": MATCH_THRESHOLD,
            "registered_persons": len(db.list_persons())}


@app.post("/register", status_code=201)
async def register(
    name: str = Form(...),
    age: Optional[int] = Form(None),
    gender: Optional[str] = Form(None),
    last_known_location: Optional[str] = Form(None),
    contact_info: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    photo: Optional[UploadFile] = File(None),
    embedding: Optional[str] = Form(None),
):
    name = name.strip()
    if not name:
        raise HTTPException(422, "Name cannot be empty.")
    if age is not None and not (0 <= age <= 120):
        raise HTTPException(422, "Age must be between 0 and 120.")
    if db.person_exists(name, contact_info):
        raise HTTPException(409, "A record with this name and contact already exists.")

    vec = await get_query_vector(photo, embedding)
    try:
        pid = db.insert_person(name, age, gender, last_known_location, contact_info, description, vec)
    except Exception as e:
        raise HTTPException(500, f"Database error: {e}")

    # Save the uploaded photo so the reviewer can see it next to match results
    if photo is not None:
        await photo.seek(0)
        PHOTO_DIR.mkdir(exist_ok=True)
        (PHOTO_DIR / f"{pid}.jpg").write_bytes(await photo.read())

    return {"status": "success", "person_id": pid, "message": "Registered (demo/consented data only)."}


@app.get("/persons")
def persons():
    return {"status": "success", "count": len(db.list_persons()), "persons": db.list_persons()}


@app.get("/persons/{person_id}")
def person(person_id: int):
    p = db.get_person(person_id)
    if not p:
        raise HTTPException(404, f"Person {person_id} not found.")
    return {"status": "success", "person": p}


@app.get("/persons/{person_id}/photo")
def person_photo(person_id: int):
    path = PHOTO_DIR / f"{person_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "No photo stored for this person.")
    return FileResponse(path)


@app.post("/match")
async def match(
    photo: Optional[UploadFile] = File(None),
    embedding: Optional[str] = Form(None),
):
    if not db.list_persons():
        return {"status": "success", "matches": [], "message": "No registered records to compare against.",
                "disclaimer": DISCLAIMER}

    query = await get_query_vector(photo, embedding)
    try:
        top, skipped = top_matches(query, k=3)
    except Exception as e:
        raise HTTPException(500, f"Matching error: {e}")

    matches = []
    for score, rec in top:
        above = score >= MATCH_THRESHOLD
        matches.append({
            "person_id": rec["id"],
            "name": rec["name"],
            "age": rec["age"],
            "gender": rec["gender"],
            "location": rec["last_known_location"],
            "contact_info": rec["contact_info"],
            "description": rec["description"],
            "similarity_score": round(score, 4),
            "above_demo_threshold": above,
            "verification_status": "REQUIRES_HUMAN_REVIEW" if above else "LOW_SIMILARITY_REQUIRES_HUMAN_REVIEW",
        })

    any_above = any(m["above_demo_threshold"] for m in matches)
    msg = "Possible candidates found. Verify manually." if any_above else \
        "No candidate exceeded the demo threshold. Low-similarity candidates shown for reference only."
    if not matches:
        msg = "No valid stored embeddings to compare against."
    return {"status": "success", "matches": matches, "any_above_threshold": any_above,
            "threshold_used": MATCH_THRESHOLD, "skipped_invalid_records": skipped,
            "message": msg, "disclaimer": DISCLAIMER}