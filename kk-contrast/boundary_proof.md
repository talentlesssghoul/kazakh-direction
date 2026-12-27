# When the last letter of one word predicts the wrong neighbour

This note proves a narrow result about a character-count baseline, then measures how often its prediction survives real names. The [forecast](PREFIX.md) was recorded after observing earlier reversals and before the enumerations below. Raw refers here to an **unnormalized dot product after punctuation removal**. The char_raw baseline elsewhere in this package instead retains punctuation.

## 1. A signed count prediction

Let g be the count vector of all contiguous character strings with lengths 3 to w, where w is 3, 4 or 5. Lowercase the text and join words with a single space. Form a contrast

**M = (g(q⁺) − g(q⁻)) · (g(d⁺) − g(d⁻)).**

Here q⁺ requests A → B and q⁻ exchanges the two endpoints. Documents d⁺ and d⁻ mention the names in the same order, and only the position of the final н changes. A positive M is correct. Cosine scoring replaces each g with its own normalized vector.

| Role | Forward | Reverse |
|---|---|---|
| Sentence query | A қаласынан B қаласына қалай жетуге болады | B қаласынан A қаласына қалай жетуге болады |
| Clean field query | қайдан A қайда B | қайдан B қайда A |
| Document, A first | … A қаласынан B қаласына … | … A қаласына B қаласынан … |
| Document, B first | … B қаласына A қаласынан … | … B қаласынан A қаласына … |

For an exact control, A and B are ten-character codes with an alphabet disjoint from the surrounding template. They have the same four-character suffix and a longest common prefix of length h. The preceding subject is Жолаушы or Ол. The following word begins with к or ж. Codes are built by exchanging two adjacent characters in a string of distinct code letters. They are mechanism controls, not additional Kazakh words.

Only substrings covering a distinguishing part of a name and the end of its **preceding** word can affect M. Substrings inside a name occur in both orders. Trailing contexts of the two positions in the field query cannot contribute because the last four code characters are equal. In the sentence query both names are followed by the same start of қала. A space with no preceding letter can distinguish the first and second query position, but both documents contain the same occurrences of each space-prefixed name. Contexts that follow the last inflected noun in the document contain no code letters.

Write n for the span length, i for the number of name letters and j for the number of letters from the preceding word. A distinguishing crossing requires

**i + j + 1 = n,  i > h,  j ≥ 1,  3 ≤ n ≤ w.**

The 1 counts the space. In the sentence query every such crossing contributes +1 to M. The ending before the second city has the same three suffixes н, ан, нан as the source marker in the document. In the field query the ending on қайдан before the source matches the suffix of қаласынан for j = 1, 2. The ending on қайда before the goal matches қаласына for j = 1. Each match points in the wrong direction. The combined contribution is −[j ≤ 2] − [j = 1], where brackets denote indicators. Reversing the order of the document names leaves this prediction unchanged.

| Maximum width w | Common prefix h | Sentence M | Fields M |
|---:|---:|---:|---:|
| 3 | 0 | +1 | −2 |
| 4 | 0 | +3 | −5 |
| 4 | 1 | +1 | −2 |
| 5 | 0 | +6 | −8 |
| 5 | 1 | +3 | −5 |
| 5 | 2 | +1 | −2 |
| 3, 4 or 5 | ≥ w − 2 | 0 | 0 |

For this construction, **the shortest distinguishing span has length h + 3**. This is the length needed to reach a different letter from the preceding word through a space. The result describes contribution to this contrast. It does not equate entire document vectors.

The dot-product prediction and the corresponding cosine sign held in all 2,400 programmed comparisons on codes (100 constructions, three maximum widths, two query formats, two frames, two mention orders). The sign under separate vector normalization was checked computationally. It is not asserted for arbitrary strings.

## 2. Names from the actual dictionary

We recombined the 136 distinct strings in cities.tsv and stations.tsv in all 9,180 unordered pairs, including the original demonstrations. Each contributed four document contrasts. Reversing the query again would give the same observation. The counts below use w = 5.

| Prefix length | Pairs | Comparisons per format | Sentence correct / tie / wrong | Fields correct / tie / wrong |
|---|---:|---:|---:|---:|
| 0 | 8,635 | 34,540 | 34,540 / 0 / 0 | 0 / 0 / 34,540 |
| 1 | 439 | 1,756 | 1,756 / 0 / 0 | 0 / 0 / 1,756 |
| 2 | 91 | 364 | 364 / 0 / 0 | 10 / 0 / 354 |
| ≥3 | 15 | 60 | 0 / 60 / 0 | 8 / 44 / 8 |

For example, **Ақтау and Ақтөбе** share Ақт. The span н ақт cannot expose their first different letter. All four contexts yielded two cosine ties, one for each query format. This does not prevent a contextual scorer from succeeding. BGE ranked the correct document in 119/120 direct sentence decisions with shared prefixes and 120/120 with the same names rematched to different initial letters. The first ratio is 99.17%, above the 80% forecast. The two matched lists are descriptive controls.

**The 26 departures from the sign forecast at w = 5 are informative.** Ten field comparisons with h = 2 involved Қазан and another name beginning with Қа. For Қазан and Қарағанды, the suffix of the name itself in Қазан Қайда adds the positive crossings н қ, н қа, ан қ and ан қа. Alongside two negative terms this changes the raw margin from −2 to +2 in the first name order. Four more comparisons at h ≥ 3 involve Қазалы and Қазан, where the same extra channel breaks a predicted tie. Finally Ереван / Ерейментау, Саран / Сарыағаш and Талдықорған / Талғар each contribute four raw ties turned into small nonzero margins by cosine normalization. Removing normalization restores those 12 ties. These are post-hoc explanations of the residuals.

[All widths and signs](results/prefix.tsv) · [all exceptions](results/prefix_exceptions.tsv) · [all shared-prefix contrasts](results/prefix_three.tsv) · [four neural controls](results/prefix_models.tsv). The deterministic [enumeration](prefix.py) hashes the complete stream including nonexceptions. No uncertainty interval is appropriate for the exhaustive enumeration **of this specified list**. Generalization to natural queries requires separate evidence.
