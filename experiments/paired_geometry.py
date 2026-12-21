"""Paired geometric retention on fixed images. Uses only the standard library."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ARCHIVE = HERE / "evidence" / "paired_geometry.csv"
DIGEST = "dee1aa4f813db5d60c07d6f8377c7c7818c504bb8ae8efa6535b98c5c3d09221"
LITE, GEO = "pilotbind_lite", "geo_v4_common"
TASKS = ("Clean", "JPEG25", "Crop90", "OffCenterCrop80", "Rotate+10", "Crop90+JPEG50", "Crop90+JPEG25")
LABELS = ("原图", "JPEG 25", "中心裁剪 90%", "偏心裁剪 80%", "旋转 +10°", "裁剪 90% 再 JPEG 50", "裁剪 90% 再 JPEG 25")
METHODS = (LITE, GEO)


def index(rows):
    by = {}
    valid = {(m, j, t) for m in METHODS for j in range(32) for t in TASKS + ("natural",)}
    for row in rows:
        m, j, t = row["method"], int(row["source"]), row["task"]
        key = (m, j, t)
        if key in by or key not in valid:
            raise ValueError(f"Unexpected or repeated slot {key}")
        if row["label"] not in ("W", "F", "U", "N") or row["decoded"] not in ("0", "1"):
            raise ValueError("Invalid verdict")
        if (row["label"] == "W" or row["correct"] == "1") and row["decoded"] != "1":
            raise ValueError("A usable identifier is required")
        if t == "natural":
            if row["correct"] != "" or row["domain"] != "natural":
                raise ValueError("A control has no issued identity")
        else:
            if row["correct"] not in ("0", "1") or row["domain"] != ("SDP" if j % 2 else "COCO"):
                raise ValueError("Incomplete or inconsistent pairing")
        by[key] = row
    if set(by) != valid:
        raise ValueError("Incomplete panel")
    return by


def read():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("The paired geometry file does not match the report")
    with ARCHIVE.open(encoding="utf-8", newline="") as stream:
        return index(csv.DictReader(stream))


def flip_pvalue(block_totals):
    """Two-sided random sign reference, conditional on equal odds per block."""
    target = abs(sum(block_totals))
    dist = Counter({0: 1})
    for v in block_totals:
        combined = Counter()
        for k, count in dist.items():
            combined[k - v] += count
            combined[k + v] += count
        dist = combined
    return sum(c for x, c in dist.items() if abs(x) >= target) / sum(dist.values())


def measure(by, tasks):
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS):
        raise ValueError("Specify unique processing conditions")
    counts, outcomes = [], []
    for m in METHODS:
        keep, right = [], []
        for j in range(32):
            batch = [by[m, j, t] for t in tasks]
            right.append(int(all(r["correct"] == "1" for r in batch)))
            keep.append(int(right[-1] and all(r["label"] == "W" for r in batch)))
        counts.extend([sum(right), sum(keep)])
        outcomes.append(keep)
    delta = [b - a for a, b in zip(*outcomes, strict=True)]
    blocks = [sum(delta[i:i + 2]) for i in range(0, 32, 2)]
    return tuple(counts), delta.count(-1), delta.count(1), flip_pvalue(blocks)


def report(by):
    groups = [(name, (t,)) for name, t in zip(LABELS, TASKS, strict=True)]
    groups.extend([("五项几何同时通过", TASKS[2:]), ("七项同时通过", TASKS)])
    for name, tasks in groups:
        yield name, measure(by, tasks)


def main():
    by = read()
    print("条件\tLite正确编号\tLite正确认证\tGeo正确编号\tGeo正确认证\t只Lite\t只Geo\t分组双侧p")
    for name, (counts, left, right, p) in report(by):
        print(name, *counts, left, right, f"{p:.6g}", sep="\t")
    for m in METHODS:
        extra = sum(by[m, j, "natural"]["label"] == "W" for j in range(32))
        wrong = sum(by[m, j, t]["label"] == "W" and by[m, j, t]["correct"] != "1"
                    for j in range(32) for t in TASKS)
        print(f"{m}: 无签发通过 {extra}/32, 错编号通过 {wrong}/224")


if __name__ == "__main__":
    main()
