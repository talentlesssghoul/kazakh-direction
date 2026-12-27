"""Design, file validation, scoring polarity and anonymous review checks."""

import csv
import io
import itertools
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import field_review
import fields
from decode import parse
from prefix import expected, partners
from punctuation import FORMS, MASKS, documents, methods, planned, request


class FieldsTest(unittest.TestCase):
    def test_forms(self):
        items = planned()
        self.assertEqual(32, len(items))
        for p in items:
            d = documents(p)
            self.assertEqual(len(d), 16)
            for i in range(0, 16, 4):
                for j, k in [(0, 3), (2, 1)]:
                    x, y = d[i + j], d[i + k]
                    self.assertEqual(Counter(x), Counter(y))
                    self.assertNotEqual(x, y)
                    self.assertEqual(
                        x.replace("қаласынан", "қаласына"),
                        y.replace("қаласынан", "қаласына"),
                    )
            z = [request(p, k, 0) for k in FORMS]
            self.assertEqual(len(z), len(set(z)))
            for k in MASKS:
                q = [request(p, k, j) for j in range(4)]
                for orig, rev in ((0, 3), (2, 1)):
                    self.assertEqual(Counter(q[orig]), Counter(q[rev]))
                    self.assertEqual(
                        q[orig].replace("Қайдан", "Қайда"),
                        q[rev].replace("Қайдан", "Қайда"),
                    )
                self.assertEqual(q[0].replace(".", "").replace(":", ""), z[0])
                self.assertEqual(q[0].count(".") + q[0].count(":"), k.count("1"))

    def test_methods(self):
        v = np.array([[[3, 1], [-1, -3], [2, 2], [-2, -2]]])
        for m in methods(v).values():
            self.assertTrue((m > 0).all())
        for m in methods(-v).values():
            self.assertTrue((m < 0).all())
        self.assertFalse(methods(np.ones_like(v))["reverse"].any())
        self.assertFalse(methods(np.ones_like(v))["move_n"].any())

    def test_fields(self):
        items = fields.records()
        self.assertEqual(Counter({0: 64, 1: 64}), Counter(r[-1] for _, r in items))
        good = {}
        for case, r in items:
            score = []
            for q in case["queries"]:
                words = q.replace(".", "").replace(":", "").split()
                source = words[1]
                results = [
                    int((source + " қаласынан") in doc) for doc in case["passages"]
                ]
                self.assertEqual(sum(results), 1)
                score.append(results)
            good[r[0]] = score
        result = fields.score(good)
        self.assertEqual(result["one_query"]["full"]["wins"], 256)
        self.assertEqual(result["subtract_reverse"]["bare"]["wins"], 128)
        self.assertEqual(result["subtract_reverse"]["gap_pp"], 0)
        with self.assertRaises(ValueError):
            fields.score({})
        tie = fields.score({k: [[1, 1]] * 4 for k in good})
        self.assertEqual(tie["subtract_reverse"]["bare"]["ties"], 128)

    def test_colon_review(self):
        cases = field_review.pilot(True)
        self.assertEqual(len(cases), 32)
        self.assertEqual(
            Counter(x[1].split()[0] for x, _ in cases),
            Counter({"Қайдан:": 16, "Қайдан": 16}),
        )
        for r, ans in cases:
            self.assertIn(
                r[1].split()[1].rstrip(".") + " қаласынан", r[2 + int(ans == "B")]
            )

    def test_colon(self):
        test = fields.records(True)
        self.assertEqual(len(test), 292)
        pred = {}
        for item, meta in test:
            qq = item["queries"]
            for a, b in zip(qq[:2], qq[2:], strict=True):
                self.assertEqual(a.replace(":", ""), b.replace(":", ""))
                self.assertEqual(Counter(a), Counter(b))
                self.assertNotEqual(a, b)
            pred[item["id"]] = [
                [
                    int(q.split()[1].rstrip(".") + " қаласынан" in d)
                    for d in item["passages"]
                ]
                for q in qq
            ]
        scores = fields.score(pred, True)
        self.assertEqual(scores["subtract_reverse"]["after_goal"]["wins"], 292)
        self.assertEqual(scores["one_query"]["after_source"]["wins"], 584)

    def test_roles(self):
        entries = fields.records(roles=True)
        self.assertEqual(len(entries), 292)
        for ex, r in entries:
            for i, q in enumerate(ex["queries"]):
                target = r[3] ^ (i % 2)
                v = q.replace(":", "").replace(".", "").split()
                name = v[v.index("Қайдан") + 1]
                self.assertIn(name + " қаласынан", ex["passages"][target])
                self.assertEqual(
                    q.replace("Қайдан", "Қайда"),
                    ex["queries"][i ^ 3].replace("Қайдан", "Қайда"),
                )
        panels = field_review.pilot(roles=True)
        self.assertEqual(len(panels), 32)
        used = set()
        for r, key in panels:
            v = r[1].replace(":", "").replace(".", "").split()
            name = v[v.index("Қайдан") + 1]
            self.assertIn(name + " қаласынан", r[2 + int(key == "B")])
            used.update(v[1::2])
        self.assertEqual(len(used), 64)
        for r, key in field_review.pilot(colon=True):
            self.assertFalse(used.intersection(r[1].replace(".", "").split()[1::2]))

    def test_axis_controls(self):
        from axes import summary

        sign = np.array([[[1, 1, -1, -1], [-1, 1, -1, 1], [-1, -1, -1, -1]]])
        x = summary(sign)[0]
        self.assertAlmostEqual(x[0], 1 / 3)
        self.assertAlmostEqual(x[1], 1 / 3)
        self.assertAlmostEqual(x[2], 0)
        self.assertAlmostEqual(x[3], 1 / 3)
        self.assertAlmostEqual(x[4], 1 / 3)
        self.assertAlmostEqual(x[6], 1 / 3)

    def test_label_controls(self):
        from colon import inputs
        from label_control import Form

        for original, _docs, _ in inputs(("1111",)):
            queries = Form(original.p).queries()
            self.assertEqual(queries[:4], original.queries())
            for j, q in enumerate(queries):
                names = [q.index(x.name) for x in (original.p.a, original.p.b)]
                self.assertEqual(names[0] < names[1], j % 4 in (0, 3))
                self.assertEqual(q.count(":"), 2)
                self.assertEqual(q.count("."), 2)

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.jsonl"
            for row in (
                [[0, 1]] * 3,
                [[True, 0]] * 4,
                [[0, float("nan")]] * 4,
                [[0, "0"]] * 4,
            ):
                f.write_text(json.dumps({"id": "bad", "scores": row}))
                with self.assertRaises(ValueError):
                    fields.read(f)
            f.write_text((json.dumps({"id": "dup", "scores": [[0, 0]] * 4}) + "\n") * 2)
            with self.assertRaises(ValueError):
                fields.read(f)

    def test_review(self):
        cases = field_review.pilot()
        self.assertEqual(Counter({"A": 16, "B": 16}), Counter(v for _, v in cases))
        for line, ans in cases:
            src = line[1].replace(".", "").split()[1]
            self.assertIn(src + " қаласынан", line[2 + int(ans == "B")])
        with tempfile.TemporaryDirectory() as d:
            a, b = [Path(d) / (n + ".tsv") for n in "ab"]
            for f in (a, b):
                out = io.StringIO()
                w = csv.writer(out, delimiter="\t")
                w.writerow(field_review.COLUMNS)
                for line, ans in cases:
                    w.writerow(line[:4] + [ans, "3", "3", "3", ""])
                f.write_text(out.getvalue())
            z = field_review.result(a, b)
            self.assertEqual(
                z, {"n": 32, "same_label": 32, "joint_gold": 32, "review": []}
            )
            a.write_text(field_review.blank())
            with self.assertRaises(ValueError):
                field_review.read(a)

    def test_prefix(self):
        for field, truth in [(0, [6, 3, 1, 0]), (1, [-8, -5, -2, 0])]:
            self.assertEqual([expected(5, h, field) for h in range(4)], truth)
        groups = partners()
        self.assertEqual(
            Counter(itertools.chain(*groups["overlap"])),
            Counter(itertools.chain(*groups["control"])),
        )
        self.assertTrue(all(a[:3] == b[:3] for a, b in groups["overlap"]))
        self.assertTrue(all(a[:1] != b[:1] for a, b in groups["control"]))

    def test_response(self):
        for s, ok, kind, vote in [
            ("**A**", True, "bold", "A"),
            (" A", True, "space", "A"),
            ("B", True, "exact", "B"),
            ("A", False, "truncated", ""),
            ("AB", True, "other", ""),
        ]:
            self.assertEqual(parse(s, ok), (kind, vote))


if __name__ == "__main__":
    unittest.main()
