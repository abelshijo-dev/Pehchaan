"""Turn test_dataset/people/<person_name>/*.jpg into registered/ + found/ + manifest.csv.
First image of each person -> registered/, the rest -> found/. Run from repo root:
    python frontend/tools/organize_dataset.py
Edit the ages/locations in manifest.csv afterwards."""
import csv, shutil
from pathlib import Path

root = Path("test_dataset")
src = root / "people"
rows = []
for person in sorted(p for p in src.iterdir() if p.is_dir()):
    imgs = sorted(i for i in person.iterdir() if i.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(imgs) < 2:
        print(f"SKIP {person.name}: needs at least 2 photos"); continue
    for folder, files in (("registered", imgs[:1]), ("found", imgs[1:])):
        out = root / folder / person.name
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy(f, out / f.name)
    rows.append([person.name, "", "", imgs[0].name, ";".join(i.name for i in imgs[1:])])
with open(root / "manifest.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["name", "age", "last_seen", "registered_img", "found_imgs"]); w.writerows(rows)
print(f"Organized {len(rows)} people. Edit {root/'manifest.csv'} to add ages and locations.")
