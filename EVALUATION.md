# Evaluation

## 1. Method

### Data and protocol

- **Test set:** the 100 receipts of the CORD v2 **test** split. They were not used to design prompts, rules or the choice of the main system.
- **Development set:** the 100 receipts of the CORD v2 **validation** split. All design decisions (prompt, number rules, OCR settings, choice of the main system) were made on these.
- The 10 receipts in `data/sample/` come from the validation split and were used only for quick checks.

**What happened in order** (so the reader can judge the protocol):

1. The first design (Docling text + `qwen2.5:3b`) was improved on the validation split from v2 to v4 and then frozen.
2. The first test run covered this design, its ablations, the baseline and a vision-only run with `qwen2.5vl:3b`.
3. The vision-only run failed on 96 of 100 receipts. We found that `qwen2.5vl:3b` does not work at all in our Ollama version (it fails even on "describe this image"). This was a bug in the setup, not a design choice, so we replaced the model with `gemma3:4b`.
4. We then compared **vision-only** and a new **hybrid** design **on the validation split only**, chose the hybrid as the main system, and only after that ran both on the test split.

All numbers below come from `scripts/evaluate.py`. Every run is saved in `results/` and logged to MLflow (`scripts/log_to_mlflow.py`).

### Metrics

| Metric | Meaning |
| --- | --- |
| **Field F1** | Micro F1 over (field, value) pairs: item name, item quantity, item price, subtotal, tax, service, discount, total. Names are compared in lower case with spaces collapsed; numbers after normalisation ("75.000" = "75,000" = 75000). This follows the usual CORD field-level metric. |
| **Total accuracy** | Share of receipts where the extracted total is exactly right. This is the most important number for a spending tracker. |
| **Valid output rate** | Share of receipts where the pipeline returned a result that passes the Pydantic schema. |
| **Review flag precision / recall** | Does the "needs review" flag fire on receipts that really have a wrong total or wrong item prices? |
| **Latency** | Seconds per receipt, median and p95, measured end to end (input check → final result). |

No LLM judge is used: all metrics are computed by code against the CORD labels. So no LLM verdicts had to be checked by hand. The failure cases in section 5 were checked by looking at the receipt photos.

### Systems

| System | Description |
| --- | --- |
| **Baseline** | Tesseract OCR + regular expressions (`baseline.py`). No LLM. |
| **First design** | Docling OCR → lines rebuilt from word positions → `qwen2.5:3b` (text only) → rules fill empty summary fields → sum check → repair step. |
| First design, 7B | Same with `qwen2.5:7b`. |
| **Vision only** (ablation) | `gemma3:4b` reads the image directly. No Docling. |
| **Hybrid** (main system) | `gemma3:4b` gets the image **and** Docling's OCR lines; rules fill empty summary fields; sum check; repair step. |

The **repair step**: if the numbers do not add up, the model sees the list of problems once and may correct its answer. The new answer is kept only if it has fewer problems.

**Hardware:** laptop with an NVIDIA RTX 4050 (6 GB), 16 GB RAM, Windows 11. All models run locally in Ollama, so the **API cost is zero**.

## 2. Main results (test split, 100 receipts)

| System | Field F1 | Item F1 | Total acc. | Total acc. (95 labelled) | Valid output | Median s | p95 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline: Tesseract + regex | 0.21 | 0.21 | 14 % | 15 % | 75 % | 0.3 | 1.4 |
| First design: Docling + qwen2.5:3b | 0.59 | 0.60 | 56 % | 59 % | 100 % | 9.1 | 16.9 |
| First design, no repair | 0.61 | 0.60 | 60 % | 63 % | 100 % | 6.0 | 10.9 |
| First design with qwen2.5:7b | 0.63 | 0.61 | 62 % | 65 % | 100 % | 15.1 | 36.2 |
| Vision only: gemma3:4b | **0.77** | **0.78** | **80 %** | **84 %** | 100 % | **7.0** | **14.4** |
| **Hybrid: gemma3:4b + Docling (main)** | 0.70 | 0.70 | **80 %** | **84 %** | 100 % | 15.2 | 26.1 |
| Hybrid, no repair | 0.70 | 0.71 | 78 % | 82 % | 100 % | 15.4 | 23.4 |
| Vision only with qwen2.5vl:3b (broken, see 1.) | 0.03 | 0.03 | 4 % | 4 % | 4 % | – | – |

"Total acc. (95 labelled)": 5 test receipts have no total in the label, because they print only a subtotal (see DATA.md). Every system returns a total for them, which is counted as wrong. Without these 5 receipts the best systems get **84 %** of totals right.

### Validation split (100 receipts) – the numbers used for decisions

| System | Field F1 | Total acc. | Median s | p95 s |
| --- | --- | --- | --- | --- |
| Baseline (first regex version) | 0.18 | 8 % | 0.5 | 2.3 |
| First design v2 (OCR fixes + repair) | 0.44 | 48 % | 10.5 | 17.0 |
| First design v3 (+ example in prompt, quantity rule, rule fallback) | 0.63 | 68 % | 11.3 | 16.7 |
| First design v4 (+ subtotal rule, retry on loops) – frozen | 0.63 | 68 % | 10.2 | 14.4 |
| Vision only: gemma3:4b | **0.77** | 89 % | **7.6** | 14.3 |
| Hybrid: gemma3:4b + Docling | 0.76 | **91 %** | 15.8 | 23.8 |

**Why the hybrid is the main system.** On the validation split the hybrid had the best total accuracy (91 % vs 89 %), and the total is the number a spending tracker needs most. It also keeps Docling, the new framework, in the main path. The vision-only model had a slightly higher field F1 (0.77 vs 0.76) and is twice as fast. The two were very close, so we chose by the main metric we had named in the specification.

**What the test split shows.** On the test split both reach the same total accuracy (80 %), and vision-only has a clearly higher field F1 (0.77 vs 0.70). So the small gain from Docling's text that we saw on validation **did not carry over** to the test split. We report this as it is (see 3.2).

## 3. Ablations

### 3.1 Repair step

| Pair | Total acc. without → with repair | Field F1 without → with |
| --- | --- | --- |
| First design (qwen2.5:3b) | 60 % → 56 % | 0.61 → 0.59 |
| Hybrid (gemma3:4b) | 78 % → 80 % | 0.70 → 0.70 |

The repair step **hurt** the small text model and helped the vision model a little. With `qwen2.5:3b`, the repair step changed 11 answers, and in 4 of them it turned a **correct** total into a wrong one. Receipt 053 shows why: OCR misread one item price (42,000 instead of 47,000), so the items did not add up to the correct subtotal. Instead of fixing the item, the model changed the correct subtotal and total so that they matched the wrong items. Then the check found "no problems" and the new answer was kept. **The repair step makes numbers consistent, not correct.** The printed total is usually the most reliable number on a receipt (large print, one line), so a better rule would be: the repair step may not change the total. We did not add this rule, because we found it on the test split.

With the stronger vision model the repair step was used on 14 receipts and gave +2 points of total accuracy. With 100 receipts, a difference of 2–4 receipts is within noise, so we do not claim that the repair step is clearly useful.

### 3.2 Docling text: hybrid vs vision only

Per field on the test split (precision / recall):

| Field | Vision only | Hybrid |
| --- | --- | --- |
| name | 0.62 / 0.69 | 0.54 / 0.66 |
| quantity | 0.79 / 0.93 | 0.69 / 0.77 |
| price | 0.81 / 0.89 | 0.75 / 0.83 |
| subtotal | 0.62 / 0.52 | **0.81** / 0.52 |
| tax | 0.78 / 0.71 | 0.76 / 0.54 |
| total | 0.82 / 0.84 | 0.82 / 0.84 |

Why receipts got a wrong total (automatic grouping by `scripts/error_report.py`, test split):

| Cause | Vision only | Hybrid |
| --- | --- | --- |
| Payment line (cash) taken as total | **10** | 6 |
| No total in the label | 5 | 5 |
| One digit misread | 2 | 4 |
| Digit added or dropped | 2 | 2 |
| Total not found | 0 | 1 |
| Other | 1 | 2 |
| **Wrong in total** | **20** | **20** |

The two systems make **different mistakes**. Docling's lines help the model see which number belongs to the "TOTAL" label, so the hybrid takes the cash line as the total less often (6 vs 10). But OCR mistakes in the text (misspelled names, wrong digits) sometimes mislead the model, so names, quantities and some digits get worse. In the end the two effects cancel out for the total. This suggests a better design for future work: use the vision model's answer and use Docling's text only to check the total line.

### 3.3 Model size (first design)

`qwen2.5:7b` instead of `qwen2.5:3b`: total accuracy 56 % → 62 % and field F1 0.59 → 0.63, but the median time grows from 9.1 s to 15.1 s, and p95 from 17 s to 36 s. On a 6 GB GPU the 7B model and the OCR models do not fit together, so part of the 7B model runs on the CPU. A 4B vision model gave a much larger gain than a larger text model.

### 3.4 Design history: what Docling needed

Two things had to change before Docling was useful for receipts (found on validation, see `src/receiptlens/ocr.py`):

1. Docling's default OCR confidence threshold (0.5) removed most item names, because EasyOCR gives small receipt text a low confidence (0.2–0.6). We use 0.1.
2. Docling's `export_to_markdown()` put item names and prices into **different** text blocks, so the model could not see which price belongs to which item. We rebuild the receipt lines ourselves from the positions of Docling's OCR cells ("REAL GANACHE | 16,500").

## 4. "Needs review" flag

| System (test) | Flag precision | Flag recall |
| --- | --- | --- |
| First design, no repair | 0.97 | 0.81 |
| First design (with repair) | 0.98 | 0.76 |
| Vision only | 0.86 | 0.69 |
| Hybrid | 0.80 | 0.82 |

On the hybrid, 82 % of the receipts with a wrong total or wrong item prices are flagged for review, and 80 % of the flagged receipts really have an error. The repair step lowers recall for the first design: it makes some wrong answers look consistent, so they are no longer flagged (see 3.1 and case 5.2).

## 5. Latency and cost

Median seconds per step on the test split:

| System | OCR (Docling) | Model | Repair (when used) | Total median | Total p95 |
| --- | --- | --- | --- | --- | --- |
| Hybrid | 3.7 | 8.3 | 4.5 (59 receipts) | 15.2 | 26.1 |
| Vision only | – | 5.8 | 4.1 (41 receipts) | 7.0 | 14.4 |
| First design | 3.3 | 3.5 | 3.2 (62 receipts) | 9.1 | 16.9 |

The hybrid is about twice as slow as vision only, because the OCR models and the vision model share the 6 GB GPU and the prompt is longer. For a person who adds a few receipts a day, 15 s per receipt is acceptable. Cost: 0 (everything runs locally); no API key is needed.

## 6. Failure analysis (hybrid, test split)

The cases were found with `scripts/error_report.py` and then checked by looking at the receipt photos.

### 6.1 Receipt 035 – a payment line was taken as the total (flagged)

- **Receipt:** TOTAL 54,000 · CASH 104,000 · CHANGE 50,000.
- **System:** total = 104,000.
- **Why:** on the photo, one digit of "54,000" is faded ("5⁴,000"), while the CASH line is printed cleanly. The model chose the clean number. This is the most common error of both vision systems (6 of 20 errors for the hybrid, 10 for vision only).
- **Did the check help?** Yes: the items add up to 54,000, which does not match 104,000, so the receipt was flagged for review. The repair step did not fix the total.
- **Possible fix:** a rule that the total must be close to the items' sum, or must equal cash − change.

### 6.2 Receipt 029 – a wrong answer that looks right (not flagged)

- **Receipt:** 6 items plus two sub-items with price 0, SUB. TOTAL 132,636 · RESTAURANT TAX 13,264 · GRAND TOTAL 145,900.
- **System:** total = 132,636 (the subtotal), no subtotal; the two 0-price sub-items were listed as items; "SKEWERED SHUMAI" and "SKEWERED TOFU ROLL" were merged into one item.
- **Why:** "GRAND TOTAL" is on a line together with a card payment ("BCA EDC [145,900]"), and the model chose the SUB. TOTAL line.
- **Why it was not flagged:** the missing item (12,727) and the confusion between subtotal and total almost cancel out: items + tax = 133,173, which is within the 1 % tolerance of 132,636. **The sum check cannot catch errors that happen to add up.** This is a silent error, the worst kind for a spending tracker.
- **Possible fix:** a smaller tolerance, or extra checks (e.g. the total must be the largest summary number).

### 6.3 Receipt 040 – unit price instead of line total, and a misread digit (flagged)

- **Receipt:** 2 × Snack Lestari = 54,000; 2 × Bakery = 14,000; total 68,000.
- **System:** prices 27,000 and 7,000 (the unit prices), total 48,000.
- **Why:** the receipt prints both a unit price and a line total; the model took the unit price, although the prompt asks for the line total. The total "68,000" was read as "48,000" (one digit wrong).
- **Did the check help?** Yes: 34,000 ≠ 48,000, so it was flagged.

### 6.4 First design, receipt 053 – the repair step broke a correct answer

See 3.1: the repair step changed the correct subtotal and total to match a misread item price. This shows a general risk of "self-correction" with a check that tests consistency only.

### 6.5 Label without a total (receipts 009, 037, 039, 057, 076)

These receipts print only a "Sub Total". The CORD label correctly has no total, but every system returns the subtotal as the total. For a spending tracker this answer is useful, but the metric counts it as wrong. This is a limit of the metric, not of the system.

## 7. Limits and future work

- **Small test set:** 100 receipts, so differences of a few points are not reliable.
- **One data source:** all CORD receipts come from Indonesia. We did not test receipts from Hungary or Turkey.
- **OCR quality** is the main limit of every design that uses text: in the first design, half of the wrong totals came from misread digits.
- **Ideas:** do not let the repair step change the printed total; check the total against cash − change; use Docling's text only as a check for the vision model's total instead of as input.
