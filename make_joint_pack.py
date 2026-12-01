import csv
import random
import shutil
import zipfile
from pathlib import Path

rng = random.Random(42)

er_imgs = Path("outputs/eraser_colab_pack/images")
er_msks = Path("outputs/eraser_colab_pack/masks")
er_pairs = [(p, er_msks / p.name) for p in sorted(er_imgs.glob("*.png")) if (er_msks / p.name).exists()]

tp_dir = Path(r"D:\datasets\archive (1)\CASIA2\Tp")
gt_dir = Path(r"D:\datasets\archive (1)\CASIA2\CASIA 2 Groundtruth")
tp_map = {p.stem: p for p in tp_dir.iterdir() if p.is_file()}
ca_all = [(tp_map[g.stem[:-3]], g) for g in sorted(gt_dir.glob("*_gt.png")) if g.stem[:-3] in tp_map]
ca_pairs = rng.sample(ca_all, min(250, len(ca_all)))

out_dir = Path("outputs/joint_colab_pack")
(out_dir / "images").mkdir(parents=True, exist_ok=True)
(out_dir / "masks").mkdir(parents=True, exist_ok=True)

rows = []

for i, (ip, mp) in enumerate(er_pairs):
    img_rel = f"images/eraser_{i:04d}{ip.suffix.lower()}"
    msk_rel = f"masks/eraser_{i:04d}.png"
    shutil.copy2(ip, out_dir / img_rel)
    shutil.copy2(mp, out_dir / msk_rel)
    rows.append({"id": f"eraser_{i:04d}", "dataset": "eraser", "image": img_rel, "mask": msk_rel})

for i, (ip, mp) in enumerate(ca_pairs):
    img_rel = f"images/casia_{i:04d}{ip.suffix.lower()}"
    msk_rel = f"masks/casia_{i:04d}.png"
    shutil.copy2(ip, out_dir / img_rel)
    shutil.copy2(mp, out_dir / msk_rel)
    rows.append({"id": f"casia_{i:04d}", "dataset": "casia", "image": img_rel, "mask": msk_rel})

with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "dataset", "image", "mask"])
    writer.writeheader()
    writer.writerows(rows)

zip_path = Path("outputs/joint_forensics_pack.zip")
if zip_path.exists():
    zip_path.unlink()

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p != zip_path:
            zf.write(p, p.relative_to(out_dir))

print(f"Eraser pairs: {len(er_pairs)} | CASIA pairs: {len(ca_pairs)} | Total: {len(rows)} | Zip: {zip_path}")
