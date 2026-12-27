"""Construction and scoring invariants. No weights or network required."""

import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import analysis as s
import corpus
from lexical import matrices
from resources import digest
from stimuli import pairs


class DesignTest(unittest.TestCase):
    def test_frozen(self):
        for line in Path("protocol.sha256").read_text().splitlines():
            h, p = line.split()
            self.assertEqual(h, digest(Path(p)))

    def test_groups(self):
        ps = list(pairs())
        self.assertEqual(
            Counter(p.split for p in ps), {"test": 32, "demo": 4, "transfer": 8}
        )
        names = [e.name for p in ps for e in (p.a, p.b)]
        self.assertEqual(len(set(names)), len(names))
        for p in ps:
            self.assertEqual(len(set(p.queries())), 8)
            self.assertEqual(len(set(p.documents())), 24)
            self.assertFalse(set(p.queries()) & set(p.documents()))

    def test_balance(self):
        for p in pairs():
            for style in ("head", "short"):
                words = [Counter(p.route(style, i).split()) for i in range(4)]
                self.assertEqual(words[0], words[2])
                self.assertEqual(words[1], words[3])
                self.assertEqual(words[0] == words[1], style == "head")
            for i in range(4):
                for frame in range(2):
                    self.assertEqual(
                        len(p.document("long", frame, i).split()),
                        len(p.document("head", frame, i).split()),
                    )

    def test_one_moved_letter(self):
        for p in pairs():
            for frame in (0, 1):
                for i in (0, 1):
                    x = p.document("head", frame, i)
                    y = p.document("head", frame, i ^ 3)
                    self.assertEqual(Counter(x), Counter(y))
                    self.assertEqual(Counter(x.split()), Counter(y.split()))
                    left, right = (p.b, p.a) if i else (p.a, p.b)
                    for entity in (left, right):
                        self.assertEqual(
                            entity.form(0, "head", p.domain),
                            entity.form(1, "head", p.domain) + "н",
                        )
                    self.assertEqual(
                        x.replace(
                            left.form(0, "head", p.domain),
                            left.form(1, "head", p.domain),
                        ),
                        y.replace(
                            right.form(0, "head", p.domain),
                            right.form(1, "head", p.domain),
                        ),
                    )

    def test_unambiguous_direction(self):
        for p in pairs():
            a = matrices(p, p.documents())
            for i in range(8):
                for j in range(24):
                    self.assertEqual(a["grammar"][i][j], float(i % 2 == j % 2))
                    self.assertEqual(
                        a["order"][i][j],
                        float((i % 2) ^ (i // 2 % 2) == (j % 2) ^ (j // 2 % 2)),
                    )
                for j in range(8, 16, 2):
                    self.assertEqual(a["words"][i][j], a["words"][i][j + 1])

    def test_synthetic_document_count(self):
        p = next(pairs())
        self.assertEqual(p.query("short", 0), "Алматыдан Астанаға қалай жетуге болады?")
        self.assertEqual(
            p.document("head", 0, 3), "Жолаушы Алматы қаласына Астана қаласынан келді."
        )
        for j, text in enumerate(p.documents()):
            info = corpus.extract(text)
            # Documents with four words can be below the natural corpus minimum.
            if len(text.split()) >= 5:
                self.assertIsNotNone(info)
                self.assertEqual(info["src"], (p.a, p.b)[j % 2].name)
                self.assertEqual(info["order"], "to" if j // 2 % 2 else "from")

    def test_news_filter(self):
        reject = [
            "Жолаушы Алматыдан Алматыға кеше келді.",
            "Жолаушы Алматыдан Астанаға кеше келмейді.",
            "Жолаушы Алматыдан Астанаға, одан Алматыға қайтып келді.",
            "Ол Алматыдан басқа қалаға келді.",
            "Ол Алматыдан Астанаға емес, Семейге келді.",
            "Ол Алматыдан Астанадан жолға шықты.",
            "Бұл Алматыдан Астанаға қатысты жай ғана дерек.",
        ]
        for t in reject:
            self.assertIsNone(corpus.extract(t), t)
        keep = corpus.extract("Бүгін Алматыдан Астана қаласына жаңа пойыз келді.")
        self.assertEqual(
            (keep["src"], keep["dst"], keep["style"]), ("Алматы", "Астана", "mixed")
        )


class ScoreTest(unittest.TestCase):
    def test_alternative_hypotheses(self):
        # A query-invariant bias for one document can overwhelm a genuine signal.
        biased = np.tile([[0.82, 0.60], [0.80, 0.61]], (4, 1))

        def evaluate(x):
            return s.comparison((x[:2, 0] - x[:2, 1])[:, None])

        self.assertEqual(evaluate(biased), (0.5, 0, 0))
        self.assertEqual(evaluate(s.transformed(biased)["reverse"]), (1, 1, 0))
        flat = biased[[0, 0] * 4]
        self.assertEqual(evaluate(s.transformed(flat)["reverse"]), (0.5, 0, 1))
        wrong = biased[[1, 0] * 4]
        self.assertEqual(evaluate(s.transformed(wrong)["reverse"]), (0, 0, 0))

    def test_counterfactual(self):
        r = np.random.default_rng(42)
        x = r.normal(size=(8, 14))
        vals = s.transformed(x)
        invariant = x + r.normal(size=14)
        for name in ("reverse", "role", "balanced"):
            np.testing.assert_allclose(vals[name], s.transformed(invariant)[name])
        np.testing.assert_allclose(vals["balanced"][0], -vals["balanced"][1])
        np.testing.assert_allclose(vals["balanced"][0], vals["balanced"][2])

    def test_corpus_products(self):
        x = np.arange(24, dtype=float).reshape(4, 6)
        ys = [1, 0, 0, 1, 0, 1]
        m = s.news_margins(x, ys)
        self.assertEqual(m.shape, (4, 9))
        self.assertEqual(
            sorted(m[0]), sorted([i - j for i in (1, 2, 4) for j in (0, 3, 5)])
        )

    def test_signs(self):
        self.assertEqual(s.ci([0, 0])["sign_p"], 1)
        self.assertEqual(s.ci([1, 1, 1, 1])["sign_p"], 0.125)
        self.assertEqual(s.ci([0, 1, -1])["sign_p"], 1)


if __name__ == "__main__":
    unittest.main()
