"""Reconstruct the geometry overview from the stored v4.1 table."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIGNAL = ("Clean", "JPEG70", "JPEG25", "Blur3", "Noise005", "Resize0.75", "Erasing25", "Regen06")
GEO = ("Crop90", "Crop80", "OffCenterCrop80", "Rotate+10", "Rotate-12", "Rot+8+Crop90")
COMBINED = ("Crop90+JPEG50", "Crop90+JPEG25")


def counts(points, names):
    if len(set(names)) != len(names):
        raise ValueError("Repeated condition")
    total = sync = passed = 0
    for name in names:
        n, s, w = (points[name][k] for k in ("n", "sign_sync", "wm"))
        if n != 32 or not 0 <= w <= s <= n:
            raise ValueError(f"Invalid condition {name}")
        total += n
        sync += s
        passed += w
    return total, sync, passed


class EvidenceTests(unittest.TestCase):
    def test_table(self):
        p = ROOT / "reports" / "v4_1_fair_sota" / "geopilot_v4_1_summary.json"
        saved = json.loads(p.read_bytes())["geopilot_v4"]
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        for name, group in (("原图与七项常规处理", SIGNAL), ("六项裁剪与旋转", GEO),
                            ("裁剪后叠加 JPEG", COMBINED), ("全部八项几何处理", GEO + COMBINED)):
            n, s, w = counts(saved["test32"], group)
            self.assertEqual(lines.count(f"| {name} | {n} | {s} | {w} |"), 1)
        self.assertEqual(saved["joint_signal_reprompt"], "21/32")
        self.assertEqual(saved["joint_signal_geo_reprompt"], "17/32")
        q = saved["test32"]["BlackBoxImprint"]
        self.assertEqual((q["wm"], q["n"]), (0, 12))

    def test_reject_invalid_counts(self):
        with self.assertRaises(ValueError):
            counts({"a": dict(n=32, sign_sync=15, wm=18)}, ["a"])
        with self.assertRaises(ValueError):
            counts({}, ("a", "a"))


if __name__ == "__main__":
    unittest.main()
