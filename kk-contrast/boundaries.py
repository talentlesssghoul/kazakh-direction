"""Attribute the observed character effect. Descriptive interventions after discovery."""

from collections import Counter
from statistics import mean

from analysis import writer
from formats import inputs_for, items
from lexical import TOKEN, cosine


def features(text, names, treatment):
    words = TOKEN.findall(text.lower())
    text = " ".join(words)
    targets = []
    offsets = []
    for m in TOKEN.finditer(text):
        if m.group() in names and m.start() > 0:
            k = m.start()
            offsets.append(k)
            if text[k - 2 : k] == "н ":
                targets.append(k)
    result = Counter()
    for width in (3, 4, 5):
        for left in range(len(text) - width + 1):
            right = left + width
            chunk = text[left:right]
            before_name = any(left <= i - 2 and right > i for i in offsets)
            n_before_name = any(left <= i - 2 and right > i for i in targets)
            if treatment == "drop_pre" and before_name:
                continue
            if treatment == "drop_n" and n_before_name:
                continue
            if treatment == "only_n" and not n_before_name:
                continue
            if treatment == "drop_a" and before_name and "а " in chunk:
                continue
            result[chunk] += 1
    return result


def win(v):
    return 0.5 if abs(v) <= 1e-9 else int(v > 0)


def main():
    out = []
    for split in ("test", "new"):
        for treatment in ("all", "only_n", "drop_n", "drop_a", "drop_pre"):
            results = [[], []]
            for p in items():
                if p.split != split:
                    continue
                _, q, d = inputs_for(p)
                names = {p.a.name.lower(), p.b.name.lower()}
                qs = [features(s, names, treatment) for s in q[:4]]
                ds = [features(s, names, treatment) for s in d]
                for i, j in ((0, 3), (2, 1), (4, 7), (6, 5)):
                    for t in range(2):

                        def dot(a, b):
                            # With no eligible chunk, the indicator has no vote.
                            return cosine(a, b) if a and b else 0

                        f = qs[2 * t]
                        r = qs[2 * t + 1]
                        margin = (
                            dot(f, ds[i])
                            - dot(f, ds[j])
                            - dot(r, ds[i])
                            + dot(r, ds[j])
                        )
                        results[t].append(win(margin))
            for name, v in zip(("expanded", "fields"), results, strict=True):
                out.append([split, treatment, name, len(v), mean(v), v.count(0.5)])
                print(*out[-1])
    writer(
        "boundaries.tsv", ["split", "control", "format", "pairs", "acc", "ties"], out
    )


if __name__ == "__main__":
    main()
