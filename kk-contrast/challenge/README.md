# A Kazakh direction test in 576 decisions

Internal evaluation material. This is a diagnostic fixture, not a proficiency ranking. The templates have not received independent native-speaker review. All tickets, travel records and translation scenarios are synthetic. Nothing here states that a route, service, railway station or schedule exists.

**Give a model only** [cases.jsonl](cases.jsonl). Each line is one query and two possible passages, A and B. Select the passage whose direction matches the query. Treat a how-to question as specifying the endpoints only. Do not require the document to answer how to travel. The goal is to retrieve a mention of that journey. For a free-form model decide how to score noncompliant answers before running it.

| Set | Disjoint name pairs within set | Matched choices of documents | Queries |
|---|---:|---:|---:|
| Short travel reports | 32 | 128 | 256 |
| Translating between languages | 8 | 32 | 64 |
| Two-line ticket, case close to name | 32 | 64 | 128 |
| Two-line ticket, case on station noun | Same 32 as the near tickets | 64 | 128 |

The order of the names inside two competing documents is identical. Both candidates use the same multiset of words. Moving a final Cyrillic н (U+043D) between two word endings reverses the answer. Each document pair has two opposite queries and opposite gold letters. Candidate order is balanced and fixed across the two queries. The rows are shuffled. IDs are content fingerprints. This is an open test with reconstructible labels, not a secret held-out challenge.

## Evaluate

Save UTF-8 JSON Lines, one row per ID. Use the exact original ID and an answer from A, B, tie. An explicit tie gives half credit for individual accuracy and no credit for the two-way check. Missing, duplicate, extra or invalid responses fail validation. The key in [answers.tsv](answers.tsv) is for evaluation only.

```json
{"id":"5400c590c5b23644","answer":"B"}
```

From the parent folder with standard Python 3.11 or newer, run

```sh
python3 challenge.py score predictions.jsonl
```

On each set report individual accuracy, the fraction of strict two-way successes and the fraction choosing the same document twice. Compare effects at the level of an unordered name pair. Template variants, repeated directions and the two orders of a list are dependent. Do not pool the four sets as independent natural examples.

To regenerate with NumPy installed, use `python3 challenge.py check` to check the file hashes against the generator, or `python3 challenge.py export` to write the files. With the accompanying raw scores, `python3 challenge.py replay large` reproduces E5-large-instruct. Other keys are `e5`, `qwen` and `bge`.

## Limits and shortcuts

- All queries state the origin or source language first. A small closed-world parser can solve them, as shown in test_challenge.py. This is an intentional positive control. Do not train on the templates or answer key and then claim open-domain generalization.
- The short reports have cross-word character matches. In the distant ticket pair all counts of contiguous word spans of lengths 1 through 4 and normalized character spans of lengths 1 through 34 match. A model using only those count vectors has no document-side signal. It can still exploit positions, longer context, syntax or row boundaries.
- The authoring process used an AI assistant. Neither semantic preferences nor stylistic naturalness have yet been rated by independent speakers. A review sheet and procedure are provided separately. License and external distribution are reserved for an explicit author decision.

## Additional 128-row punctuation check

[fields.jsonl](fields.jsonl) is a separate diagnostic on the 32 new pairs in holdout.tsv. Each row includes two documents and four queries ordered forward and reverse with punctuation, then forward and reverse without it. No index or training is needed. Use only that file as model input. For each query score both documents, with higher scores indicating more relevance. Keep the same query prefix, model and scaling for both directions and both formats. Keep full precision.

Supply one UTF-8 JSON line per ID with a four-by-two array. This is an example of the format with illustrative scores.

```json
{"id":"5d198fc313b971a2","scores":[[0.72,0.71],[0.61,0.63],[0.66,0.77],[0.64,0.65]]}
```

Run `python3 fields.py score scores.jsonl` from the parent folder, or use `python3 fields.py replay large` to check the original E5-large-instruct results. The other replay keys are e5, qwen, bge, base and kaz. `python3 fields.py check` verifies the input set and [separate key](field_key.tsv). The 'forward' column uses zero-based indices. Keep the key away from models and annotators.

The direct score averages 256 individual choices. The contrast score subtracts each passage's reverse-query score from its forward score and compares the two differences. This yields 128 comparisons. Reversing both queries also reverses the answer, so counting it twice adds no information. The gap is accuracy with punctuation minus accuracy without, in percentage points. Compare separately for each model and exclude neither difficult rows nor ties.

## Move a single colon

The [replication inputs](colon.jsonl) have 292 rows and the same interface. Here the two queries with the colon following Қайда come first (mask 0110), followed by two with the colon following Қайдан (mask 1100). The period after the first name stays put. This is a separate test on 73 fresh name pairs. Give a scorer only the input file. Keep the [key](colon_key.tsv) separate.

```sh
python3 fields.py --colon check
python3 fields.py --colon replay large
python3 fields.py --colon score scores.jsonl
```

The gap in percentage points is after_goal minus after_source. As in the discovery set, pass a matrix of raw scores in query order. The diagnostic includes 584 direct decisions or 292 comparisons using the reverse query. The [CLDR data license](../UNICODE-LICENSE.txt) applies to the place-name data.

## Keep punctuation fixed and move the letter

[roles.jsonl](roles.jsonl) contains four fully punctuated queries per document pair. Queries 0 and 1 put the source field first. Queries 2 and 3 put the destination field first. For each adjacent pair the directions are forward then backward. Compare 0 against 3, and 1 against 2, to keep the order of the two names fixed and change the correct answer by moving н. The [separate key](roles_key.tsv) has the same format. The score gap is source-first minus goal-first accuracy.

```sh
python3 fields.py --roles check
python3 fields.py --roles replay bge
python3 fields.py --roles score scores.jsonl
```

The 292 document pairs here also appear in the colon set. They are two different interventions on the same name pairs, not 584 separate matched examples.
