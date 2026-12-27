# Reproduction guide

Run from this folder. Nothing in the default verification path loads a model, contacts a service, or needs a key. The data package is a snapshot. Use an independent working copy for a rerun because measurement scripts write to results/. Preserve the original before comparing variants.

## 1. Verify the recorded findings

With Python 3.11+ and the standard library, run

```sh
python3 audit.py
python3 demo.py --check
python3 review.py
python3 field_review.py
python3 field_review.py --colon
python3 field_review.py --roles
python3 fields.py --roles check
python3 fields.py check
python3 fields.py --colon check
python3 fields.py --colon replay large
python3 challenge.py score predictions.jsonl
```

The last command is optional. Supply responses in the format described in [the test README](challenge/README.md). The evaluator rejects duplicate, incomplete, extra and invalid responses. The other checks need no submitted predictions.

The audit uses direct scalar comparisons of saved scores. It deliberately does not import the NumPy analysis code. The full package includes SHA256SUMS. A pre-flight audit should be run on an untouched copy. A mismatch after rerunning a model can reflect a different numerical backend, latency fields in metadata or an actual result change. Keep the original and compare the score differences directly. The integrity check is for the saved snapshot.

The automated offline replay is `python3 replay.py`. It copies the portable records to an isolated temporary directory, reruns the tests and scalar audit, rebuilds summary tables and checks them byte for byte. No corpus or model is needed. The snapshot analysis environment was CPython 3.14.11 and NumPy 2.5.5. A different NumPy version may change the final digits of a floating-point value. The lighter default review `python3 audit.py` uses the standard library and verifies the headline outcomes directly.

With NumPy available, the individual steps for rebuilding the tables from the recorded scores are

```sh
python3 -m unittest discover -v
python3 analysis.py all
python3 letter.py
python3 sensitivity.py
python3 readout.py controlled
python3 readout.py news
python3 stations.py prove
python3 stations.py analyze
python3 anchor.py
python3 formats.py lexical
python3 formats.py analyze
python3 boundaries.py
python3 layout_check.py analyze
python3 pool.py controlled analyze
python3 pool.py news analyze
python3 cascade.py controlled
python3 cascade.py news
python3 reader_analysis.py
python3 decode.py analyze
python3 prefill.py
python3 kaz_pair.py analyze
python3 prefix.py
python3 prefix_models.py analyze
python3 punctuation.py analyze
python3 weights.py
python3 colon.py analyze
python3 resolution.py
python3 context_test.py analyze
python3 news_fields.py analyze
python3 challenge.py check
python3 challenge.py replay large
python3 demo.py --check
```

On the Studio host put all model runs, corpus passes and full tests through the shared queue in the actual working directory. The example command for one step, assuming KK_CACHE and KK_PY point to the chosen cache and interpreter, is

```sh
~/.local/bin/studio run --wait heavy -- /usr/bin/env KK_CACHE="$KK_CACHE" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 "$KK_PY" -B -u measure.py controlled e5 large qwen bge
```

The other commands below describe the individual Python entry points. On Studio use the same queue wrapper for each heavy step. No serving process is needed.

## 2. Raw data dictionary

- [cities.tsv](cities.tsv) has four excluded demonstration pairs and 32 test pairs. Each name has its case suffixes listed. [languages.tsv](languages.tsv) lists eight other pairs. [stations.tsv](stations.tsv) lists 32 different city pairs for a stricter test. [extra.tsv](extra.tsv) extends the search dictionary for news. These are lexical forms for an experiment, not an official toponym guide.
- [stimuli.py](stimuli.py) defines controlled inputs. Index 0 is A from, B to. Index 1 is B from, A to. Index 2 is B to, A from. Index 3 is A to, B from. Indices 0 and 2 are the same direction, as are 1 and 3. Indices 0 and 3 retain the order A, B. Indices 2 and 1 retain B, A.
- Each `results/controlled/MODEL.jsonl` line stores a group key and the full 8 × 24 score matrix. Queries are four short forms followed by four common-noun forms. Documents cross three styles (short, head, long), two frames and four indices, with the index varying fastest. The two pairs of columns for the first one-letter frame are (8,11) and (10,9), zero-based. Add four for the next frame.
- In `results/news/MODEL.jsonl` columns follow the order of [news.tsv](results/news.tsv) within each key. Direction 0 has the alphabetically earlier source. Only IDs, hashes, endpoints, selections and scores are retained. All positive-versus-opposite comparisons within one key receive equal weight before averaging across keys.
- In `results/stations/` the 8 × 8 whole matrices use four orientations of the near and the far forms. The 10 × 8 line matrices hold eight location-role phrases and two generic questions against the eight possible individual fields. [stations.py](stations.py) contains the exact order. Line selection uses the name at the start of the row, with no role label. The separate grammar control reads the ending.
- In `results/reader/` the selected A/B logits are unnormalized. Gold 0 denotes A, 1 denotes B. The last two columns indicate whether that letter was actually the highest scoring token over the vocabulary. These first-token comparisons do not grade a generated sentence.
- The pool files contain direction-aware and direction-agnostic results. In *.pool.jsonl each row contains the group, form, frame, order of roles, query index, scoring rule, number of candidates, unordered hit, directional hit and first relevant rank. The independent rerun in *_search/ retains the first eight candidates and the winners of all tested alternatives. Raw shortlists allow reranking to be checked offline.
- In results/formats/ each key contains opposing queries for each listed format, followed in the matrix by eight fixed-name report columns. The new set reuses the ticket names in the short report frames. In results/layouts/ the two city and two station queries score the same 32 pairs in five document layouts. See FORMAT.md and layout_check.py.
- The three principal encoder IDs are e5, large, qwen. The joint cross-encoder is bge. Scores in a raw matrix are rounded to ten decimal places for recording. The tolerance for an equal score is 10⁻⁹. Numbers in summary tables are fractions. Percentage points are obtained by multiplying differences by 100.
- [H1](results/h1.json) and [H2](results/h2.json) correspond to the two criteria in [PROTOCOL.md](PROTOCOL.md). [letter.json](results/letter.json), [stations.json](results/stations.json), [reader.json](results/reader.json) and *_search.tsv are follow-on analyses. The `sign_p` field tests a zero shift only when used on a contrast. It should not be used to claim accuracy above a 50% reference. Descriptive positive proportions have a zero baseline in the general summary routine.

## 3. Rebuild from original inputs

### Retrieval

Recorded setup — Mac Studio, Apple M5 Max, 36 GB, PyTorch MPS, float32, eager attention, sets of 32 ordered by token length. Python 3.12.16, torch 2.5.1, transformers 4.57.6, tokenizers 0.22.2, safetensors 0.8.0, numpy 1.26.4. Model and tokenizer metadata including the input hash are in the *.meta.json files. No remote Python model code. The analysis tables were also checked using standard Python on the same machine. Exact GPU outputs on another machine are not guaranteed. [Decimal sensitivity](results/resolution.tsv) rounds each stored score independently before subtraction. This is a serialization test, not a rerun with quantized weights. The masks are four-character strings, including leading zeros.

Use an empty KK_CACHE directory with adequate free space for the public files. Without this variable the default is ./cache. The download script reserves 50 GiB free for the Studio volume. It uses Python 3.11+ and curl, pins revisions and checks the downloaded weights, corpus files and tokenizers. It does not send credentials. Model inference after downloading runs offline. No paid API or subscription is required.

```sh
python3 resources.py e5 large qwen bge leipzig kazakhNews
python3 corpus.py leipzig kazakhNews --build
python3 lexical.py controlled
python3 lexical.py news
python3 measure.py smoke e5 large qwen bge
python3 measure.py controlled e5 large qwen bge
python3 measure.py news e5 large qwen bge
python3 tokencheck.py
python3 stations.py prove
python3 stations.py e5
python3 stations.py large
python3 stations.py qwen
python3 stations.py bge
python3 formats.py e5
python3 formats.py large
python3 formats.py qwen
python3 formats.py bge
python3 layout_check.py e5
python3 layout_check.py large
python3 layout_check.py qwen
python3 layout_check.py bge
python3 pool.py controlled e5
python3 pool.py controlled large
python3 pool.py controlled qwen
python3 pool.py news e5
python3 pool.py news large
python3 pool.py news qwen
python3 cascade.py controlled --infer
python3 cascade.py news --infer
```

For other hardware select `--device cpu` or `--device cuda` on neural entry points. Then rebuild summaries as in Section 1. Check the regenerated news manifest against the snapshot before trusting a comparison. The two original CSV files may include personal names. The scripts retain raw fragments only in the local KK_CACHE. Do not redistribute that cache.

### Secondary checkpoint comparison

After the initial experiment we added a separate parent/specialist comparison. [KazEmbed-V5](https://huggingface.co/Nurlykhan/kazembed-v5) lists [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) as its base. Both use query and passage prefixes and mean pooling. We did not perform training. The model weights are separate public snapshots, not a controlled rerun of their training. Exact input ID hashes for the full set go to results/kaz_pair/*.meta.json. This comparison never changes the pre-specified mean of the other three encoders.

```sh
python3 kaz_pair.py fetch
python3 kaz_pair.py base
python3 kaz_pair.py kaz
python3 kaz_pair.py analyze
```

### Text-only multiple choice

Read the two checkpoints’ licenses before obtaining the weights. This separate experiment uses MLX 0.33.0, mlx-lm 0.1.dev1013+g27402086c and transformers 5.27.1 on Apple silicon. With the pinned local weights in MODELS_DIR/<repository basename>/<revision>/, run the commands below. [reader.py](reader.py) lists the public revision and SHA-256 values. This specific MLX-LM build may not be available in package indexes. Use the archived logits for an independent check, and disclose a different runtime if replicating the inference. The entire model forward pass is scored in batches of at most 12 prompts of identical length, without padding. Both A and B must append as exactly one token.

```sh
python3 reader.py qwen2b --models-dir "$MODELS_DIR" --smoke
python3 reader.py gemma12b --models-dir "$MODELS_DIR" --smoke
python3 reader.py qwen2b --models-dir "$MODELS_DIR"
python3 reader.py gemma12b --models-dir "$MODELS_DIR"
python3 reader_analysis.py
python3 decode.py qwen2b --models-dir "$MODELS_DIR"
python3 decode.py gemma12b --models-dir "$MODELS_DIR"
python3 decode.py analyze
python3 prefill.py --infer --models-dir "$MODELS_DIR"
```

The first-token probe, the full greedy continuation of at most 12 tokens, and the Qwen follow-up after pre-filling an opening JSON field answer three different questions. The first two use byte-identical prompts and agree exactly on the two first logits. The follow-up uses the same user turn with an assistant prefix. Only the next token is graded in the latter case. No image input is used.

### Coinciding prefixes, punctuation and original contexts

Use the retrieval environment after fetching all six checkpoints. The secondary two are obtained via kaz_pair.py. Set the same KK_CACHE for all of these programs, including context_test.py and news_fields.py, which require the locally regenerated news fragments. Run the following in the source folder. The loop is a compact presentation of the six separate commands per experiment. On Studio place the inference processes in the shared heavy queue.

```sh
python3 prefix.py
python3 colon.py check
for model in e5 large qwen bge
do
    python3 prefix_models.py "$model"
done
python3 prefix_models.py analyze
for model in e5 large qwen bge base kaz
do
    python3 punctuation.py "$model"
    python3 colon.py "$model"
    python3 context_test.py "$model"
    python3 news_fields.py "$model"
done
python3 punctuation.py large --replicate
python3 colon.py large --replicate
python3 punctuation.py analyze
python3 weights.py --infer
python3 colon.py analyze
python3 resolution.py
python3 context_test.py analyze
python3 news_fields.py analyze
```

The main device was MPS, the explicit second pass was CPU. The single-precision GPU pass used batches of up to 32. E5-large on CPU used up to 16. The independent parent and specialist check used 16 rows, NumPy float64 pooling of float32 token states and unpadded token selection. A Transformers compatibility warning mentioning a Mistral tokenizer was printed for the specialist. We kept the published XLMRobertaTokenizerFast settings and checked actual IDs on the 3,517 initial inputs and all 3,456 subsequent field-study inputs. No assumption of universal tokenizer equivalence is necessary.

- prefix.py enumerates overlapping proper names as well as constructed codes. The full enumeration is reproducible from the dictionary. Summary files contain every exception and every shared-prefix case. See [the proof and counts](boundary_proof.md).
- punctuation.py uses holdout.tsv. Each raw score matrix has 23 query formats × 4 query indices as rows, and 16 documents as columns. Each mask stands for the colon after the first label, period after the first name, colon after the second label and period after the second name, respectively. Processing order and the extra comparison formats are recorded in each metadata file. There are 16 binary masks, two repositioned marks, four non-Kazakh label conditions and a full sentence. For the CPU run there are four masks only. Results labelled prior are for the first two frames, new for the other two. These words describe frames, not reused names.
- colon.py uses external.tsv. The columns and query indices are the same, with eight formats including 1100 and 0110. For the CPU run only the selected pair of masks is repeated. The second two frames are different from the extra frames in punctuation.py. No text of a real timetable is used.
- In both files query index 0 is origin first, A → B. Index 1 is origin first, B → A. Index 2 is goal first, A → B. Index 3 is goal first, B → A. For a frame starting at j, the forward/reverse pairs are (j, j+3) and (j+2, j+1). The direct score compares the correct column with the other. The paired reverse score uses the signed sum of the two correct margins. move_n compares queries (0,3) and (2,1) with no name movement. Labels other than Kazakh have their own spellings. balanced takes the difference of the two same-direction means. Computations retain full recorded decimal values.
- The labels prior and new never refer to the status of a hypothesis. Model and mask selection on the first lists is exploratory. The full/bare test on the third list, the paired specialist comparison and the colon test on the fourth list have separate internal plans. The files ending in plan.sha256 and the other version files allow consistency checks. These are not externally time-stamped registrations.
- In results/context/ each original fragment has five columns. Column 0 is unchanged, 1/2 are the two short alternatives, 3/4 the two expanded alternatives. In each pair the first is A → B and the second is B → A. The original mention order and surrounding text are held fixed. Columns are repeated consecutively for each source row in [news.tsv](results/news.tsv). Eight rows cover the full and bare formats. Original, short and head cells answer different questions. Only the original cells evaluate unedited passages.
- In results/news_fields/ all passages are original. The twelve rows are grouped by the query labels kk, ru, en. Each language has forward then reverse for 1100, followed by forward then reverse for 0110. Only labels change language. The document language and city strings stay fixed.
- [Source notice](UNICODE-LICENSE.txt) for place names. The 146 strings in external.tsv can be checked by downloading the [CLDR 48 Kazakh XML](https://raw.githubusercontent.com/unicode-org/cldr/release-48/common/main/kk.xml) and running `python3 colon.py check --cldr /path/to/kk.xml`. The XML digest and membership test are in colon.py. The actual list is sufficient for running the experiment. The name order is deterministic. The 73 groups do not share a name with earlier dictionaries.

For exact snapshot checks, use the included raw data. In particular crossover-plan.sha256 includes the prior results/kaz_summary.tsv that informed the forecast, and the context plans include the frozen manifest. Keep these in the clean copy. For independent reproductions on other hardware, run weights.py before overwriting that prior table and analyze the independently rerun parent/specialist study in a separate working copy. Never replace forecast hashes with measurements from a new run.

### Reader-facing files

`python3 demo.py` embeds the recorded per-query scores in one offline HTML file. `python3 brief.py` renders the Russian PDF using ReportLab 4.4.10 with Arial and Georgia in regular and bold. Set KK_FONTS to a local folder containing those font files if needed. The PDF already embeds the required glyph subsets. The full fonts and model weights are not bundled.

The focused English manuscript has an editable [Typst source](manuscript.typ), checked with Typst 0.15.2 and Times New Roman plus Arial. From its folder, use `typst compile manuscript.typ output/pdf/one-letter-one-colon.pdf` or the Python binding `typst.compile("manuscript.typ", output="output/pdf/one-letter-one-colon.pdf", timestamp=1798398000)`. All results were obtained before assembling the final PDF. The English text is a research draft. No venue formatting or submission is implied.

## 4. Letter vs colon and label language

The [four-cell design](ROLE_VS_SIGN.md) combines masks 1100 and 0110 with both label orders. A plus sign in [the saved patterns](results/axes_counts.tsv) means that the winning document identifies the first city in the displayed query as the origin. A minus means the second city. A zero means a tie. The four signs run left to right in the first row and then the second. Thus `++--` follows the roles in all four cells and `-+-+` makes the city immediately after the colon the destination throughout. With direct scores we count both query name orders. With subtraction the second name order produces a duplicate. The neutral-label test uses columns 4 and 5 in each block of six and has no correct answer.

The [language comparison](LABELS.md) holds the document language and place names fixed. Rows of [the result table](results/labels.tsv) give the number of individual decisions per order, the counts correct for each order, the number correct for both and the number picking the same passage for both. For direct outcomes, compare query 0 with query 3 and query 1 with query 2 to keep names in place. With subtraction, use the signed difference in each field order and reverse the reference orientation for goal-first labels when matching by name order. Begin with blinded [role tasks](challenge/roles.jsonl), then use `python3 fields.py --roles check` or `python3 fields.py --roles replay bge`. The link between role swaps and punctuation moves is more informative than either score alone.

```sh
python3 axes.py --infer
python3 axes.py
python3 label_control.py large
python3 label_control.py bge
python3 label_control.py analyze
python3 audit_roles.py
python3 field_review.py --roles
```

Only the lines using --infer or model names run new model inference. Use the same environment and Studio queue as above. The colon and role pilot sheets use non-overlapping groups of 32 pairs from the external list. This is a reader check before scientific use. No human scores have been collected.
