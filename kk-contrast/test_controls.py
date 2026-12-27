"""Extra controls for the follow-on experiments and the HTML viewer."""

import unittest
from collections import Counter

import numpy as np

import demo
import pool
import reader
import stations
from analysis import comparison, transformed
from letter import fixed_name
from lexical import grams
from readout import readouts, scores
from stimuli import pairs


class ExtraTests(unittest.TestCase):
    def test_score_views_agree(self):
        x = np.random.default_rng(99).normal(size=(8, 24))
        margin = fixed_name(x)
        tens = transformed(margin)
        view = readouts(x)
        for name, m, qi in [
            ("short", "base", 0),
            ("short_rev", "reverse", 0),
            ("head_bal", "balanced", 4),
        ]:
            a = scores(view[name], None)["fixed_head"]
            b = tens[m][qi : qi + 2, 1]
            np.testing.assert_allclose(comparison(a), comparison(b))

    def test_grids(self):
        for _k, a, b in stations.arguments():
            q, d, u, v = stations.make_inputs(a, b)
            self.assertEqual((len(q), len(d), len(u), len(v)), (8, 8, 10, 8))
            loc = stations.show_fields(a, b, d, v)
            self.assertEqual(
                loc, [[0, 3], [1, 2], [0, 3], [1, 2], [4, 7], [5, 6], [4, 7], [5, 6]]
            )
            for start in (0, 4):
                for i in range(2):
                    x = d[start + i]
                    y = d[start + (i ^ 3)]
                    self.assertEqual(grams(x), grams(y))
                    for size in range(1, 5 if start == 4 else 2):

                        def use_words(t, size=size):
                            w = t.split()
                            return Counter(
                                zip(*(w[n:] for n in range(size)), strict=False)
                            )

                        self.assertEqual(use_words(x), use_words(y))

    def test_line_format(self):
        # Test the calibration with artificial, biased scores containing a known role signal.
        s = np.zeros((8, 8))
        t = np.array(
            [[3 * j + float(i % 2 == j % 2) for j in range(8)] for i in range(10)]
        )
        _k, a, b = stations.arguments()[0]
        _, d, _, v = stations.make_inputs(a, b)
        rule = stations.gram_baseline(d, a)
        loc = stations.show_fields(a, b, d, v)
        got = stations.predict(s, t, loc, rule)
        for name in (
            "line_reverse",
            "line_matched_reverse",
            "anonymous_reverse",
            "grammar",
        ):
            np.testing.assert_allclose(got[name].argmax(0), np.arange(8) % 2)
        # An entity-independent score must leave this task tied.
        perm = stations.predict(s, t * 0, loc, rule)
        for n in stations.METHODS:
            if n != "grammar":
                self.assertFalse(perm[n].any())

    def test_pool_cutoff(self):
        for qi in (0, 1, 4, 5):
            x = np.random.default_rng(qi).normal(size=(8, 64))
            pred, r = pool.orderings(x, qi)
            self.assertEqual(pred["base"], x[qi].argmax())
            for n in (2, 4, 8):
                for mode in ("reverse", "balanced", "reverse_head", "balanced_head"):
                    self.assertIn(pred[mode + str(n)], r[:n])

    def test_one_letter_keys(self):
        n = 0
        ps = {p.key: p for p in pairs()}
        for (k, m, i, role, option, gold), q in reader.cases("test"):
            p = ps[k]
            target = p.b if i in (1, 3) else p.a
            if role:
                target = p.a if target == p.b else p.b
            self.assertIn("AB"[gold] + ") " + target.name + "\n", q)
            n += 1
        self.assertEqual(n, 2048)

    def test_demo(self):
        self.assertEqual(demo.build(), demo.Path("demo.html").read_text())
        for p in pairs():
            for idx in (8, 10, 12, 14):
                i = idx % 4
                a, b = (idx, idx + 3) if i == 0 else (idx, idx - 1)
                self.assertEqual(a % 2, 0)
                self.assertEqual(b % 2, 1)
                x = p.documents()[a]
                y = p.documents()[b]
                self.assertEqual(
                    x.index(p.a.name) < x.index(p.b.name),
                    y.index(p.a.name) < y.index(p.b.name),
                )

    def test_char_shortcut(self):
        p = next(pairs())
        q = grams(p.query("short", 0))
        d1 = grams(p.document("head", 0, 0))
        d2 = grams(p.document("head", 0, 3))
        self.assertIn("н аст", (q & d1) - (q & d2))
        self.assertFalse((q & d2) - (q & d1))


if __name__ == "__main__":
    unittest.main()
