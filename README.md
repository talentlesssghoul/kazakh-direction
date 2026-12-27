# One Letter Changes the Route. One Colon Changes the Ranking.

[**Try the four experiments**](https://huggingface.co/spaces/talentlesssghoul/kazakh-direction) · [Қазақша](kk-contrast/abstract.kk.md) · [English paper](kk-contrast/output/pdf/one-letter-one-colon.pdf) · [Русский отчёт](kk-contrast/output/pdf/kazakh-direction.pdf) · [Data](https://huggingface.co/datasets/talentlesssghoul/kazakh-direction)

Which city did the passenger leave? Move the last **н** to the other word. Both city names stay in the same order.

| Kazakh | Direction |
| --- | --- |
| Алматы қаласына**н** Астана қаласына | Almaty → Astana |
| Алматы қаласына Астана қаласына**н** | Astana → Almaty |

Now move just the **colon**. The intended trip stays the same.

| Query pattern | Correct paired decisions | Correct single-query decisions |
| --- | ---: | ---: |
| Қайдан**:** A. Қайда B | 5 / 292 | 169 / 584 |
| Қайдан A. Қайда**:** B | 285 / 292 | 372 / 584 |

These are measured choices for **multilingual-e5-large-instruct** on synthetic Kazakh passages. For a paired decision, subtract each passage’s score for the return trip from its score for the requested trip. The two columns use different units. The 292 comparisons come from 73 name pairs, with four comparisons per pair. This test followed a search over formats on other names. [Prediction written before the new names were scored](kk-contrast/COLON.md) · [Recorded counts and intervals](kk-contrast/results/colon.tsv)

**The large gain did not carry over to unedited text.** On 387 automatically selected fragments, the paired score moved from 65.5% to 61.7% across 71 groups. The 95% interval for the change includes zero. The filters also left a shortcut based on city order. [Corpus protocol](kk-contrast/PROTOCOL.md) · [Results](kk-contrast/results/news_fields.tsv)

## Check the numbers offline

Download the [pinned study archive](https://github.com/talentlesssghoul/kazakh-direction/releases/download/v1.0.0/kk-direction-study.zip) or use this repository. In a fresh copy with Python 3.11 or newer, run

```sh
cd kk-contrast
python3 audit.py
python3 fields.py --colon replay large
python3 fields.py --roles replay bge
python3 demo.py --check
```

No model download or API key is needed for these checks. To try the interactive version offline, open [demo.html](https://github.com/talentlesssghoul/kazakh-direction/releases/download/v1.0.0/demo.html) after downloading it.

- [Test your own model](kk-contrast/challenge/README.md) · [Independent review sheets](kk-contrast/challenge/review.md)
- [Reproduction guide](kk-contrast/REPRODUCE.md) · [Extended methods](kk-contrast/paper.md) · [Related work and sources](kk-contrast/SOURCES.md)
- [Results in Russian](kk-contrast/README.md) · [Manuscript source](kk-contrast/manuscript.typ) · [SHA-256 manifest](kk-contrast/SHA256SUMS)

## Status and source

[**Talentless Studio**](https://github.com/Talentless-Studio) · [@talentlesssghoul](https://github.com/talentlesssghoul) · [Kazakh LLM Lab](https://github.com/talentlesssghoul/kazakh-llm-lab)

Research draft, 28 December 2026 in Almaty. AI-assisted design, execution and writing. No peer review or independent native-speaker validation. The records describe controlled tasks. They do not measure a live ticket service or general language proficiency.

The folder `kk-contrast/` preserves version `6c7cfc8` verbatim, including the original pre-release notes. The [Unicode notice](kk-contrast/UNICODE-LICENSE.txt) covers the CLDR spellings. The package contains neither the original news prose nor model weights. This release assigns no new license to the study.
