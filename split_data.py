import random
import shutil
from pathlib import Path

src = Path(r"C:\Users\Sahil Doshi\Downloads\deepglobe\train")
dst = Path("data/dg")

# keep only images that have a matching mask
ids = sorted(p.name[:-8] for p in src.glob("*_sat.jpg")
             if (src / (p.name[:-8] + "_mask.png")).exists())
print("labelled pairs found:", len(ids))

random.Random(42).shuffle(ids)
n_trainval = int(0.9 * len(ids))
splits = {"trainval": ids[:n_trainval], "test": ids[n_trainval:]}

for name, items in splits.items():
    (dst / name / "img").mkdir(parents=True, exist_ok=True)
    (dst / name / "mask").mkdir(parents=True, exist_ok=True)
    for i in items:
        shutil.copy(src / f"{i}_sat.jpg", dst / name / "img")
        shutil.copy(src / f"{i}_mask.png", dst / name / "mask")
    print(name, len(items))