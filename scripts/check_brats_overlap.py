# Checks whether any "local" patient is actually a BraTS 2021 case.
# Kaggle: attach the BraTS 2021 Task 1 dataset and your uploaded local data, set the accelerator to None (CPU), run.
# Takes about 15-25 minutes for 1,251 BraTS cases. Uses no GPU quota.
import os, re, glob, json, tarfile, numpy as np, nibabel as nib
from concurrent.futures import ThreadPoolExecutor

INPUT_ROOT = "/kaggle/input"
LOCAL_HINT = "local"      # part of the path of your local dataset (lower case), e.g. the dataset name; "" = search everything
SPLIT_JSON = None         # optional: path to split.json from a BraTS run, to see which split a match belongs to
EXTRACT_DIR = "/kaggle/temp/brats21_extracted"

PAT = re.compile(r"^(BraTS2021_\d+)_(flair|t1ce|t1|t2|seg)\.nii(\.gz)?$", re.I)

def brats_cases(root):
    found = {}
    for dp, _, files in os.walk(root):
        for f in files:
            m = PAT.match(f)
            if m:
                found.setdefault(m.group(1), {})[m.group(2).lower()] = os.path.join(dp, f)
    return {k: v for k, v in found.items() if "flair" in v and "seg" in v}

brats = brats_cases(INPUT_ROOT)
if not brats:
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    for t in sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "*.tar*"), recursive=True), key=os.path.getsize, reverse=True):
        print("extracting", t, flush=True)
        with tarfile.open(t) as tf:
            tf.extractall(EXTRACT_DIR)
    brats = brats_cases(EXTRACT_DIR)
print("BraTS cases:", len(brats))

def small(path):
    """FLAIR downsampled 4x in every direction, z-scored on brain voxels: a fingerprint robust to file format."""
    im = nib.as_closest_canonical(nib.load(path))
    d = np.asanyarray(im.dataobj).astype(np.float32)
    if d.shape != (240, 240, 155):
        return None
    d = d[:240, :240, :152].reshape(60, 4, 60, 4, 38, 4).mean((1, 3, 5))
    m = d > 0
    if m.sum() < 100:
        return None
    d[m] = (d[m] - d[m].mean()) / (d[m].std() + 1e-6)
    return d.ravel()

def label_counts(path):
    s = np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj)
    return tuple(int((s == v).sum()) for v in (1, 2, 4))

# local cases: every folder holding a flair or seg file that is not a BraTS file
local = {}
for f in glob.glob(os.path.join(INPUT_ROOT, "**", "*.nii*"), recursive=True):
    low = f.lower()
    if PAT.match(os.path.basename(f)) or (LOCAL_HINT and LOCAL_HINT not in low) or EXTRACT_DIR in f:
        continue
    name = os.path.basename(low)
    kind = "seg" if ("seg" in name or "label" in name or "mask" in name) else ("flair" if "flair" in name else None)
    if kind:
        local.setdefault(os.path.dirname(f), {})[kind] = f
print("local folders with FLAIR or a mask:", len(local))

loc_fp = {k: (small(v["flair"]) if "flair" in v else None) for k, v in local.items()}
loc_lc = {k: (label_counts(v["seg"]) if "seg" in v else None) for k, v in local.items()}

def brats_fp(cid):
    return cid, small(brats[cid]["flair"]), label_counts(brats[cid]["seg"])

with ThreadPoolExecutor(4) as ex:
    ref = {cid: (fp, lc) for cid, fp, lc in ex.map(brats_fp, sorted(brats))}

split = json.load(open(SPLIT_JSON)) if SPLIT_JSON else {}
def which_split(cid):
    return next((k for k, v in split.items() if cid in v), "?")

rows = []
for k in sorted(local):
    best, best_r = None, -1.0
    if loc_fp[k] is not None:
        for cid, (fp, _) in ref.items():
            if fp is not None:
                r = float(np.corrcoef(loc_fp[k], fp)[0, 1])
                if r > best_r:
                    best, best_r = cid, r
    same_mask = []
    if loc_lc[k] is not None and sum(loc_lc[k]) > 0:          # equal label volumes -> confirm voxel by voxel
        mine = np.asanyarray(nib.as_closest_canonical(nib.load(local[k]["seg"])).dataobj)
        for cid, (_, lc) in ref.items():
            if lc == loc_lc[k]:
                other = np.asanyarray(nib.as_closest_canonical(nib.load(brats[cid]["seg"])).dataobj)
                if other.shape == mine.shape and np.array_equal(other, mine):
                    same_mask.append(cid)
    verdict = "SAME AS BraTS" if (best_r > 0.98 or same_mask) else ("no match" if best is not None or loc_lc[k] else "not comparable (not 240x240x155)")
    rows.append((k.replace(INPUT_ROOT + "/", ""), verdict, best, round(best_r, 4), ",".join(same_mask)))
    print(f"{rows[-1][0]}\n   {verdict} | closest BraTS FLAIR {best} (r = {best_r:.4f}) | identical mask: {same_mask or '-'}"
          + (f" | in BraTS split: {which_split(best)}" if split and best_r > 0.98 else ""))

import csv
with open("/kaggle/working/brats_overlap_check.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([("local_folder", "verdict", "closest_brats_case", "flair_correlation", "identical_mask_cases")] + rows)
print("\nsaved /kaggle/working/brats_overlap_check.csv |", sum(r[1] == "SAME AS BraTS" for r in rows), "of", len(rows), "local folders match a BraTS case")
