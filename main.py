"""
main.py - test script for face_engine.py

  python main.py                          -> run the full test suite on test_images/
  python main.py test_images/group.jpg    -> test ONE image (prints details, saves annotated image)
  python main.py compare a.jpg b.jpg      -> similarity between two photos
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

from face_engine import (initialize_face_engine, load_image, process_image,
                         draw_results, get_aligned_face, detect_faces)

OUT_DIR = "output"


def show(result, title):
    print(f"\n=== {title} ===")
    print(f"status={result['status']} | faces={result['num_faces']} | "
          f"image_quality={result['image_quality_status']} | {result['message']}")
    for f in result["faces"]:
        emb = f["embedding"]
        emb_info = f"emb[{len(emb)}] norm={np.linalg.norm(emb):.3f}" if emb else "no embedding"
        print(f"  Face #{f['face_id']}: {f['quality_status']:<11} bbox={f['bbox']} "
              f"blur={f['metrics'].get('blur_score')} size={f['metrics'].get('face_size_px')}px "
              f"bright={f['metrics'].get('brightness')} | {emb_info}")
    for w in result["warnings"]:
        print(f"  WARNING: {w}")


def run_one(path):
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    result = process_image(path, include_aligned=True)
    dt = time.time() - t0
    show(result, f"{path}  ({dt:.2f}s)")
    if result["status"] == "SUCCESS":
        img = load_image(path)
        base = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(f"{OUT_DIR}/{base}_annotated.jpg", draw_results(img, result))
        for f in result["faces"]:
            cv2.imwrite(f"{OUT_DIR}/{base}_aligned_{f['face_id']}.jpg", f.pop("aligned_face"))
        print(f"  Saved annotated + aligned images in {OUT_DIR}/")
        json.dumps(result)  # proves the result is JSON-safe
        print("  JSON check: OK (result is JSON-serializable)")
    return result


def run_synthetic(path):
    """Make blurry / dark / bright versions of a photo and check they get flagged."""
    img = load_image(path)
    variants = {
        "BLURRY":  cv2.GaussianBlur(img, (0, 0), 12),
        "DARK":    cv2.convertScaleAbs(img, alpha=0.2, beta=0),
        "OVEREXPOSED": cv2.convertScaleAbs(img, alpha=1.0, beta=140),
        "TINY (resized to 60px wide)": cv2.resize(img, (60, int(60 * img.shape[0] / img.shape[1]))),
    }
    for name, v in variants.items():
        show(process_image(v), f"Synthetic test: {name}")


def run_error_cases():
    show(process_image("does_not_exist.jpg"), "Error test: missing file")
    show(process_image(b"this is not an image"), "Error test: corrupted bytes")
    show(process_image(b""), "Error test: empty bytes")
    show(process_image(np.zeros((0, 0, 3), np.uint8)), "Error test: empty array")


def best_embedding(result):
    usable = [f for f in result["faces"] if f["usable_for_matching"]]
    if not usable:
        return None
    biggest = max(usable, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
    return np.array(biggest["embedding"], dtype=np.float32)


def compare(a, b):
    ea, eb = best_embedding(process_image(a)), best_embedding(process_image(b))
    if ea is None or eb is None:
        print("Could not get a usable face from one of the images.")
        return
    sim = float(np.dot(ea, eb))  # embeddings are normalized -> dot product = cosine similarity
    verdict = "LIKELY SAME PERSON" if sim >= 0.40 else ("UNSURE" if sim >= 0.25 else "DIFFERENT PEOPLE")
    print(f"\nSimilarity {a} vs {b}: {sim:.3f} -> {verdict}")
    print("(Rough guide for buffalo_l: >0.40 same, <0.25 different. Member 2 will tune the threshold.)")


def run_suite():
    imgs = sorted(p for ext in ("jpg", "jpeg", "png") for p in glob.glob(f"test_images/*.{ext}"))
    if not imgs:
        print("No images found in test_images/. Add one_face.jpg, group.jpg, no_face.jpg.")
        return
    for p in imgs:
        run_one(p)
    first_face = next((p for p in imgs if "one_face" in p), imgs[0])
    run_synthetic(first_face)
    run_error_cases()
    a1, a2, b = "test_images/person_a1.jpg", "test_images/person_a2.jpg", "test_images/person_b.jpg"
    if os.path.exists(a1) and os.path.exists(a2):
        compare(a1, a2)
        if os.path.exists(b):
            compare(a1, b)
    else:
        print("\n(Add person_a1.jpg + person_a2.jpg [+ person_b.jpg] to test same-person matching.)")


if __name__ == "__main__":
    print("Loading model (first ever run downloads ~280MB)...")
    t0 = time.time()
    initialize_face_engine()
    print(f"Model ready in {time.time() - t0:.1f}s")

    args = sys.argv[1:]
    if not args:
        run_suite()
    elif args[0] == "compare" and len(args) == 3:
        compare(args[1], args[2])
    else:
        run_one(args[0])
