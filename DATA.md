# Data

## 1. CORD v2 – Consolidated Receipt Dataset

| | |
| --- | --- |
| URL | https://huggingface.co/datasets/naver-clova-ix/cord-v2 |
| Paper | Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", NeurIPS 2019 Document Intelligence Workshop |
| License | CC BY 4.0 |
| Size | 1,000 receipt images with labels: 800 train, 100 validation, 100 test (about 2.2 GB in total) |
| What we use | Validation split (100) to design prompts and rules. Test split (100) only for the final evaluation. The train split is not used. |
| Content | Photos of receipts from shops and restaurants in Indonesia. Prices are in Indonesian rupiah. No personal data. |

### How to get it

```bash
python scripts/download_cord.py                 # validation + test, about 470 MB
python scripts/download_cord.py --make-sample   # also refresh data/sample
```

The script downloads the Parquet files from Hugging Face and writes:

```
data/cord/<split>/images/000.png
data/cord/<split>/labels/000.json
```

Each label file has the original CORD label (`cord_gt_parse`) and the label converted to our schema (`receipt`).
`data/cord/` is not committed (see `.gitignore`).

### Preparation

- **Schema conversion** (`src/receiptlens/cord.py`): CORD has many fields. We keep the ones a spending tracker needs: item name, quantity, item price (line total), subtotal, tax, service charge, discount and total. Payment fields (cash, change, card) are dropped.
- **Number normalisation** (`src/receiptlens/normalize.py`): CORD writes prices as "75,000", "75.000", "Rp 43.636" or "@20.000". All are turned into numbers with the same rules that the system uses, so the comparison is fair.
- **Quality issues we found:**
  - Some fields are lists instead of strings (for example an item name printed on two lines). We join them with a space.
  - `menu` is a dict instead of a list when a receipt has only one item. We handle both.
  - Some receipts have no subtotal, or a subtotal that already includes tax. The sum check accepts both.
  - **5 of the 100 test receipts (009, 037, 039, 057, 076) have no total in the label.** We checked receipt 009 by hand: it prints only a "Sub Total" line and no separate "Total" line, so the label is correct. Our systems still return a total for these receipts (usually the subtotal, which is what the customer pays), and this is counted as wrong. For a spending tracker this answer is useful, so EVALUATION.md also reports the total accuracy on the 95 receipts that have a total in the label.

## 2. Sample data (committed)

`data/sample/` has 10 receipts from the CORD **validation** split (images and labels), so the system can be tried without downloading anything. They are not part of the test set.

## 3. Own receipts (optional, not done)

The specification planned about 20 photos of my own receipts as an extra test set. This was not done in time, so all results use CORD only (see "Limits" in EVALUATION.md).
