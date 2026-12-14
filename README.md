# Face Recognition Engine (Member 1)

Detects faces, checks photo quality, aligns faces and produces ArcFace embeddings.
Model: InsightFace `buffalo_l` (SCRFD detector + ArcFace ResNet50). CPU only.

## Setup (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```
First run downloads ~280MB of models (needs internet), then works offline.

## Run the tests
```powershell
python main.py                          # full suite on everything in test_images/
python main.py test_images/group.jpg    # one image
python main.py compare test_images/person_a1.jpg test_images/person_a2.jpg
```
Annotated images and aligned face crops are saved in `output/`.

## Integration (for Member 2)
Copy `face_engine.py` into the backend folder (it only needs `insightface`, `onnxruntime`, `opencv-python`, `numpy`).

```python
from fastapi import FastAPI, UploadFile, File, HTTPException
from face_engine import initialize_face_engine, process_image

app = FastAPI()

@app.on_event("startup")
def load_model():
    initialize_face_engine()          # load once, ~3s

@app.post("/register")
def register(file: UploadFile = File(...)):   # plain `def`: CPU work runs in a threadpool
    result = process_image(file.file.read())  # raw bytes accepted directly
    if result["status"] == "ERROR":
        raise HTTPException(400, result["message"])
    if result["status"] == "NO_FACE":
        raise HTTPException(422, result["message"])
    return result                              # already JSON-safe
```

### Input
`process_image(image)` accepts a **file path (str)**, **raw bytes** (upload contents), or a **NumPy BGR array** (OpenCV format).
JPG/PNG, any size, colour or grayscale.

### Output (always a dict, never raises)
| Field | Meaning |
|---|---|
| `status` | `SUCCESS`, `NO_FACE`, or `ERROR` (corrupted/empty/missing file) |
| `message` | Human-readable summary |
| `num_faces` | Faces found |
| `image_quality_status` | `GOOD` / `LOW_QUALITY` / `REJECTED` (best face in the photo) |
| `warnings` | Plain-English reasons (blurry, dark, too small, overexposed...) |
| `faces[]` | One entry per face (left to right): `face_id`, `bbox [x1,y1,x2,y2]`, `det_score`, `landmarks`, `quality_status`, `warnings`, `metrics`, `usable_for_matching`, `embedding` |

### Embeddings
- **512 floats** per face, already **L2-normalized** (length 1). So **cosine similarity = dot product**.
- `embedding` is a plain Python list (JSON-ready). It is `None` for REJECTED faces.
- Back to NumPy: `np.array(face["embedding"], dtype=np.float32)`
- Storage options: JSON list in the DB (simple), or `np.array(emb, dtype=np.float32).tobytes()` in a BLOB (2048 bytes); read back with `np.frombuffer(blob, dtype=np.float32)`.
- Only store/match faces where `usable_for_matching` is True.
- Group photos: each face has its own embedding. For a registration photo, require `num_faces == 1`.

### Communicating problems
- `ERROR` -> HTTP 400 with `message`
- `NO_FACE` -> HTTP 422 with `message`
- `REJECTED` / `LOW_QUALITY` -> return normally (HTTP 200) and show `warnings` in the UI so the volunteer can retake the photo. LOW_QUALITY results can still be matched, but tell the user the match is less reliable.

## Tuning
Quality thresholds are in `QUALITY_CONFIG` at the top of `face_engine.py`.
Similarity guide for buffalo_l: roughly > 0.40 same person, < 0.25 different. Always have a human verify matches.
## Backend (FastAPI)
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

Swagger docs: http://127.0.0.1:8000/docs

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | status + config |
| POST | /register | form: name*, age, gender, last_known_location, contact_info, description, photo |
| GET | /persons | list records (no embeddings) |
| GET | /persons/{id} | one record |
| POST | /match | form: photo -> Top 3 candidates |

Similarity scores are NOT proof of identity. All results require human verification.
Demo/consented data only. MATCH_THRESHOLD (env var, default 0.40) is a demo value.