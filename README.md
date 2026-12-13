# ReceiptLens

ReceiptLens reads a photo of a receipt, finds the items, prices and totals, checks that the numbers add up, and saves the result in a small spending database.

It uses **Docling** (new framework) to read the receipt text and layout, a **local vision model (gemma3:4b) in Ollama** through **LangChain** to turn the image and the text into structured data, **Pydantic** for the schema, **SQLite** for storage, **Streamlit** for the user interface and **MLflow** (second new framework) to track the evaluation runs. Everything runs locally, so no API key is needed.

![Architecture](docs/architecture.png)

## Results in short

On the 100 receipts of the CORD v2 test split:

| System | Field F1 | Total correct | Median time |
| --- | --- | --- | --- |
| Baseline: Tesseract + regex | 0.21 | 14 % | 0.3 s |
| First design: Docling text + qwen2.5:3b | 0.59 | 56 % | 9.1 s |
| Vision model only: gemma3:4b | **0.77** | **80 %** | **7.0 s** |
| **Main system: hybrid (gemma3:4b + Docling)** | 0.70 | **80 %** | 15.2 s |

The "needs review" flag catches 82 % of the receipts with a wrong total or wrong prices. The full analysis, ablations and failure cases are in [EVALUATION.md](EVALUATION.md).

## How it works

1. **Input check:** the file must be a JPG or PNG, not empty, not too large and a real image.
2. **Docling** runs OCR (EasyOCR) and layout analysis. We take Docling's OCR cells with their positions and rebuild the receipt line by line ("REAL GANACHE | 16,500"). Docling's own Markdown export splits names and prices into different blocks, so it does not work well for receipts.
3. **LangChain + Ollama:** the vision model `gemma3:4b` gets the image **and** the OCR lines and returns structured output that follows a Pydantic schema. The model copies numbers as text; our code turns them into numbers (`normalize.py`). If the output is not valid, it tries once more.
4. **Rule fallback:** if the model leaves the subtotal, tax or total empty, simple rules take it from the OCR lines.
5. **Sum check:** items must add up to the subtotal, and subtotal + tax + service − discount must equal the total. If not, the model sees the problems once and may correct its answer (repair step). If the numbers still do not add up, the receipt is marked **needs review**.
6. The result is saved in **SQLite** and shown in the **Streamlit** dashboard.

Other methods, used for the evaluation: `vlm` (vision model only, no Docling), `docling` (Docling text + small text LLM, our first design) and `baseline` (Tesseract + regular expressions, no LLM).

## Install

Tested on Windows 11 with Python 3.12 and an NVIDIA RTX 4050 (6 GB). A GPU is not required, but Docling and the models are much slower without one.

1. Install [Ollama](https://ollama.com/download) and pull the models:

   ```bash
   ollama pull gemma3:4b      # main system (vision model)
   ollama pull qwen2.5:3b     # only for the "docling" method (first design)
   ollama pull qwen2.5:7b     # optional, larger text model for comparison
   ```

2. Create a Python 3.12 environment and install the dependencies:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # GPU (optional)
   pip install -r requirements.txt
   pip install -e .
   ```

3. (Optional) Copy `.env.example` to `.env` and change the settings. No API keys are needed.

4. (Optional, only for the baseline) Install Tesseract OCR: `winget install UB-Mannheim.TesseractOCR` (Windows) or `apt install tesseract-ocr` (Linux).

The first run downloads the Docling and EasyOCR models (a few hundred MB), so it takes longer.

**Troubleshooting:** on a small GPU (6 GB), Docling's OCR models and the vision model share the memory. If Ollama fails with a CUDA error, close other programs that use the GPU (for example a second running copy of the app) and try again. Ollama not running gives the error "Cannot reach Ollama"; start it with `ollama serve`.

## Run

**Web app:**

```bash
streamlit run app/streamlit_app.py
```

Upload a receipt (for example from `data/sample/images/`), press **Read receipt**, then **Save to my spending**. The **Spending** tab shows the saved receipts.

**Command line:**

```bash
receiptlens process data/sample/images/000.png              # main system (hybrid)
receiptlens process data/sample/images/000.png --method vlm --save
receiptlens list
```

**Tests:**

```bash
pytest
```

The tests do not need Ollama or a GPU: they check number parsing, the sum check, the database, input errors (missing, empty, broken or wrong file type), line rebuilding and the repair step (with a fake model).

## Data

The system is evaluated on the public [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) receipt dataset (CC BY 4.0). Ten sample receipts (from the validation split) are in `data/sample/`. To download the full validation and test splits:

```bash
python scripts/download_cord.py
```

See [DATA.md](DATA.md) for details.

## Evaluation

```bash
python scripts/run_test_suite.py                                            # first design, ablations, baseline
python scripts/evaluate.py --method hybrid --split test --tag final         # main system
python scripts/evaluate.py --method vlm --split test --tag final            # vision-only ablation
python scripts/evaluate.py --method hybrid --split validation --limit 10    # a quick run
python scripts/field_report.py results/<run>.json                           # precision/recall per field
python scripts/error_report.py results/<run>.json                           # why totals were wrong
```

All runs can be compared in **MLflow**:

```bash
python scripts/log_to_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://127.0.0.1:5000
```

Results: see [EVALUATION.md](EVALUATION.md). The raw results of every run are in `results/`.

## Project structure

```
app/streamlit_app.py      web app
src/receiptlens/
  pipeline.py             input checks, the methods, rule fallback, repair step
  ocr.py                  Docling: image -> receipt lines
  extract.py              LangChain + Ollama: prompts and structured output
  schema.py               Pydantic models
  normalize.py            printed numbers -> numbers
  checks.py               sum check ("needs review")
  store.py                SQLite
  baseline.py             Tesseract + regex baseline
  cord.py                 CORD label conversion
  config.py               settings from environment variables
  cli.py                  command line
scripts/download_cord.py  data download
scripts/evaluate.py       evaluation of one system
scripts/run_test_suite.py evaluation of the first design, ablations and baseline
scripts/field_report.py   precision/recall per field
scripts/error_report.py   groups wrong totals by cause
scripts/log_to_mlflow.py  log results to MLflow
results/                  per-receipt results and summary.csv
docs/                     architecture diagram and the submitted specification
tests/                    smoke and unit tests
```

## Third-party models and data

- [Docling](https://github.com/docling-project/docling) (MIT) with [EasyOCR](https://github.com/JaidedAI/EasyOCR) models
- [Gemma 3](https://ollama.com/library/gemma3) (Gemma terms of use) and [Qwen2.5](https://ollama.com/library/qwen2.5) through Ollama
- [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) dataset (CC BY 4.0)
- [MLflow](https://mlflow.org/) for experiment tracking
