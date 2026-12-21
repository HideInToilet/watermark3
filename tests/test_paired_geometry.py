"""Check matched geometric outcomes and the exact paired calculation."""
import itertools
import unittest
from experiments import paired_geometry as pg


class PairedGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pg.read()

    def test_summary(self):
        text = (pg.HERE / "README.md").read_text(encoding="utf-8").splitlines()
        for name, (counts, left, right, p) in pg.report(self.data):
            a, b, c, d = counts
            self.assertEqual(d - b, right - left)
            self.assertLessEqual(b, a)
            self.assertLessEqual(d, c)
            self.assertIn(f"| {name} | {a} | {b} | {c} | {d} |", text)
            self.assertTrue(0 < p <= 1)

    def test_five_conditions(self):
        result, only_lite, only_geo, _ = pg.measure(self.data, pg.TASKS[2:])
        self.assertEqual(result, (0, 0, 3, 2))
        self.assertEqual((only_lite, only_geo), (0, 2))

    def test_pairing(self):
        rows = list(self.data.values())
        for bad in (rows[1:], rows + [rows[0]], [dict(rows[0], decoded="0", label="W"), *rows[1:]]):
            with self.assertRaises(ValueError):
                pg.index(bad)
        for group in ((), ("Clean", "Clean"), ("natural",)):
            with self.assertRaises(ValueError):
                pg.measure(self.data, group)

    def test_sign_reference(self):
        for values in ((0,) * 4, (1, -1, 0, 2), (1, 1, 1), (2, -2, 0, 2, 1, 1)):
            outcomes = [abs(sum(a*b for a, b in zip(values, v, strict=True)))
                        for v in itertools.product((-1, 1), repeat=len(values))]
            p = sum(v >= abs(sum(values)) for v in outcomes) / len(outcomes)
            self.assertEqual(p, pg.flip_pvalue(values))
