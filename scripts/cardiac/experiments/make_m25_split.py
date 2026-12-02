"""Builds the 'm25' CAMUS split used to mimic the protocol of Zhang et al., MICCAI 2025
("Adapting Vision Foundation Models for Real-time Ultrasound Image Segmentation"):
1200/400/400 images from 500 patients = 300/100/100 patients (4 images per patient: 2CH/4CH x ED/ES).
The authors' exact patient lists are not public in the paper, so this is a seeded random patient-level
split of all 500 CAMUS patients. Use it with the env var CAMUS_SPLIT_VARIANT=m25."""
import os, random
root = os.path.join(os.environ.get("CAMUS_DATASET_FOLDER", "data/CAMUS_processed"), "database_split")
ids = []
for sp in ("training", "validation", "testing"):
    with open(os.path.join(root, f"subgroup_{sp}.txt")) as f:
        ids += [l.strip() for l in f if l.strip()]
ids = sorted(set(ids)); assert len(ids) == 500, len(ids)
random.Random(2025).shuffle(ids)
parts = {"training": ids[:300], "validation": ids[300:400], "testing": ids[400:]}
for sp, pids in parts.items():
    with open(os.path.join(root, f"subgroup_{sp}_m25.txt"), "w") as f:
        f.write("\n".join(sorted(pids)) + "\n")
    print(sp, len(pids))
