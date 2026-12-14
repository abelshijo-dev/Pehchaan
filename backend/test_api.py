import json
import numpy as np
import requests

BASE = "http://127.0.0.1:8000"
rng = np.random.default_rng(1)
vecs = [rng.normal(size=512) for _ in range(3)]

for i, v in enumerate(vecs, 1):
    r = requests.post(f"{BASE}/register", data={
        "name": f"Demo Person {i}", "age": 20 + i, "last_known_location": f"Demo Location {i}",
        "contact_info": f"demo{i}@example.com", "embedding": json.dumps(v.tolist())})
    print("register", i, r.status_code, r.json())

# Query = noisy version of person 2 -> Demo Person 2 must rank first
query = vecs[1] + rng.normal(scale=0.3, size=512)
r = requests.post(f"{BASE}/match", data={"embedding": json.dumps(query.tolist())})
for m in r.json()["matches"]:
    print(m["name"], m["similarity_score"], m["verification_status"])

print("bad dim ->", requests.post(f"{BASE}/match", data={"embedding": "[1,2,3]"}).status_code)
print("bad json ->", requests.post(f"{BASE}/match", data={"embedding": "oops"}).status_code)
print("nothing ->", requests.post(f"{BASE}/match").status_code)
print("duplicate ->", requests.post(f"{BASE}/register", data={
    "name": "Demo Person 1", "contact_info": "demo1@example.com", "embedding": json.dumps(vecs[0].tolist())}).status_code)