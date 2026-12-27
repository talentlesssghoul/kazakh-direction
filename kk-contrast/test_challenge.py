"""Check label balance and independently recover routing keys from endings."""

import json
import re
import unittest
from collections import Counter

import challenge as c


class ChallengeTests(unittest.TestCase):
    def setUp(self):
        self.labels = c.gold(c.DEST / "answers.tsv")
        self.items = {
            e["id"]: e
            for e in map(json.loads, (c.DEST / "cases.jsonl").read_text().splitlines())
        }

    def test_balance(self):
        self.assertEqual(len(self.items), 576)
        self.assertEqual(len(self.labels), 576)
        self.assertEqual(set(self.items), {r["id"] for r in self.labels})
        for name in ("translations", "journeys", "ticket_near", "ticket_far"):
            answers = Counter(r["answer"] for r in self.labels if r["set"] == name)
            self.assertEqual(answers["A"], answers["B"])
        self.assertEqual(len({r["group"] for r in self.labels}), 288)
        for x in self.items.values():
            self.assertEqual(Counter(x["A"].split()), Counter(x["B"].split()))
            self.assertNotEqual(x["A"], x["B"])
            self.assertEqual(set(x), {"id", "query", "A", "B"})

    def test_recover_without_key(self):
        # Separate, regular-expression reader. The query always states the source first.
        source = re.compile(
            r"(\w+) (?:қаласынан|тілінен|қаласының орталық теміржол вокзалынан)\b"
        )
        for row in self.labels:
            x = self.items[row["id"]]
            (a,) = source.findall(x["A"])
            (b,) = source.findall(x["B"])
            q = x["query"].removeprefix("Мәтінді ").split()[0]
            self.assertNotEqual(q.startswith(a), q.startswith(b))
            self.assertEqual("A" if q.startswith(a) else "B", row["answer"])

    def test_null_models(self):
        for answer in ("A", "B", "tie"):
            pred = dict.fromkeys(self.items, answer)
            for r in c.score(self.labels, pred).values():
                self.assertEqual(r["accuracy"], 0.5)
                self.assertEqual(r["both_correct_rate"], 0)
            pred.pop(next(iter(pred)))
            with self.assertRaises(ValueError):
                c.score(self.labels, pred)

    def test_oracle(self):
        gold = {r["id"]: r["answer"] for r in self.labels}
        for r in c.score(self.labels, gold).values():
            self.assertEqual(r["accuracy"], 1)
            self.assertEqual(r["both_correct_rate"], 1)
            self.assertEqual(r["same_document_rate"], 0)


if __name__ == "__main__":
    unittest.main()
