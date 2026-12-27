import json
import unittest
from pathlib import Path

import probe
from stimuli import pairs


class ProbeReplay(unittest.TestCase):
    def test_queries(self):
        for p in pairs():
            q = probe.queries(p.a.name, p.b.name, translation=p.domain == "language")
            self.assertEqual(list(q), p.queries()[4:])

    def test_antisymmetry(self):
        x = [[0, 2], [1, 3], [1, 3], [1, 3]]
        self.assertEqual(probe.contrast(x)["answer"], "tie")
        x[0][0] += 1
        self.assertEqual(probe.contrast(x)["answer"], "A")
        y = [x[i] for i in (1, 0, 3, 2)]
        self.assertEqual(probe.contrast(y)["answer"], "B")
        x[2][1] = float("nan")
        with self.assertRaises(ValueError):
            probe.contrast(x)

    def test_by_model(self):
        tests = {p.key for p in pairs() if p.split == "test"}
        ref = json.loads(Path("results/letter.json").read_text())
        for name, r in ref.items():
            if name == "dense":
                continue
            n = 0
            with Path("results/controlled", name + ".jsonl").open() as f:
                for line in f:
                    obj = json.loads(line)
                    if obj["key"] not in tests:
                        continue
                    for a, b in [(8, 11), (10, 9), (12, 15), (14, 13)]:
                        for side in (0, 1):
                            v = obj["scores"]
                            scores = [
                                [v[i ^ side][a], v[i ^ side][b]] for i in range(4, 8)
                            ]
                            answer = probe.contrast(scores)["answer"]
                            n += 0.5 if answer == "tie" else int(answer == "AB"[side])
            self.assertEqual(n / 256, r["head_balanced"]["mean"])


if __name__ == "__main__":
    unittest.main()
