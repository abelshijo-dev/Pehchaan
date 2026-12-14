import inspect, json, os, sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "face_recognition"))
import numpy as np
import cv2
from face_engine import initialize_face_engine, process_image

print("SIGNATURE:", inspect.signature(process_image))
initialize_face_engine()

IMG = sys.argv[1]  # path to a clear face photo
try:
    result = process_image(cv2.imread(IMG))   # try as a BGR array
    print("Accepted: BGR array")
except Exception as e:
    print("Array failed:", e)
    result = process_image(IMG)               # try as a file path
    print("Accepted: file path")

def show(o, indent=0):
    pad = " " * indent
    if isinstance(o, dict):
        for k, v in o.items():
            print(f"{pad}{k}: ", end="")
            if isinstance(v, (dict, list)) and not (isinstance(v, list) and v and not isinstance(v[0], (dict, list))):
                print(); show(v, indent + 2)
            else:
                s = str(v)
                print(f"{type(v).__name__} len={len(v) if hasattr(v,'__len__') else ''} {s[:80]}")
    elif isinstance(o, list):
        for i, v in enumerate(o[:2]):
            print(f"{pad}[{i}]"); show(v, indent + 2)
    else:
        print(pad + str(o)[:80])

show(result)