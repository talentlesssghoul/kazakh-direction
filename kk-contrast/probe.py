"""Four-form probe for an already retrieved pair. Standard library only.

Provide raw model scores, with higher meaning better. This module never contacts
a model, parses a document, chooses endpoints or retrieves the initial shortlist.
"""

import math


def queries(origin, destination, *, translation=False):
    """Input uninflected city names, or Kazakh names of languages such as қазақ."""
    a, b = (str(s).strip() for s in (origin, destination))
    if not a or not b or a.casefold() == b.casefold():
        raise ValueError("Two distinct endpoints are required")
    source, goal = ("тілінен", "тіліне") if translation else ("қаласынан", "қаласына")

    def label(x, y, rev):
        first, second = x + " " + source, y + " " + goal
        fragment = second + " " + first if rev else first + " " + second
        if translation:
            return "Мәтінді " + fragment + " қалай аударуға болады?"
        return fragment + " қалай жетуге болады?"

    return (
        label(a, b, False),
        label(b, a, False),
        label(a, b, True),
        label(b, a, True),
    )


def contrast(scores):
    """Columns = documents, rows = queries() in the returned order."""
    rows = [list(map(float, r)) for r in scores]
    if len(rows) != 4 or any(len(r) != 2 for r in rows):
        raise ValueError("Supply a 4 by 2 score matrix")
    if any(not math.isfinite(x) for r in rows for x in r):
        raise ValueError("Non-finite score")
    result = [(a + c - b - d) / 2 for a, b, c, d in zip(*rows, strict=True)]
    delta = result[0] - result[1]
    return {
        "answer": "tie" if abs(delta) <= 1e-9 else ("A" if delta > 0 else "B"),
        "scores": result,
        "margin": delta,
    }
