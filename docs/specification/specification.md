# ReceiptLens – Reading Receipts and Tracking Spending with Local AI

Mehmet Lale WHS58X - lalemehmet449@gmail.com

## Introduction

Keeping track of spending from paper receipts is slow and boring. ReceiptLens takes a photo of a receipt, reads the items, prices and totals, and saves them in a small spending database. It uses Docling to read the receipt layout, a local LLM through Ollama and LangChain to turn the text into structured data, and Streamlit for the user interface. The main data is the public CORD receipt dataset.

## Main objectives

The system is for people who want to track their spending without typing receipts by hand.

Main features:

* **Upload a receipt photo** (JPG or PNG) in a Streamlit web app or from a command line tool.
* **Extract structured data:** item name, quantity, item price, subtotal, tax and total. The result is validated with a Pydantic schema.
* **Check the numbers:** the system adds up the item prices and compares the sum with the subtotal and total. If they do not match, it marks the receipt as "needs review" and shows the problem to the user.
* **Save and show spending:** results are saved in SQLite. A simple dashboard shows total spending per day and the most expensive items.
* **Handle errors:** empty or broken files, images with no text, a model that is not running and invalid LLM output (with one retry).

Optional extensions:

* A second extraction path with a vision-language model (no separate OCR step), so the two approaches can be compared.
* Experiment tracking with MLflow for all evaluation runs.
* A small set of my own receipts (about 20 photos) to test the system on real, non-Indonesian receipts. Card numbers and names will be covered before use.

## Data sources

|Source|URL|License|Size|Use|
|-|-|-|-|-|
|CORD v2 (Consolidated Receipt Dataset)|https://huggingface.co/datasets/naver-clova-ix/cord-v2|CC BY 4.0|1,000 receipt images with labels (800 train, 100 validation, 100 test), about 2.2 GB in total. The test split is about 230 MB.|Validation split for prompt design, test split for the final evaluation|
|Own receipt photos (optional)|–|My own data|About 20 images|Extra test on receipts from a different country|

**Preparation:** a download script will get only the validation and test splits with the Hugging Face `datasets` library. The ground truth labels (JSON) will be converted into the same Pydantic schema the system produces. Prices will be normalised (for example, "75,000" and "75.000" both become 75000) so that the comparison is fair. The repository will contain only a small sample of 10 images; the rest is downloaded by the script.

CORD receipts are from Indonesian shops and restaurants. They contain no personal data.

## Architecture

![Architecture diagram](architecture-spec.png)

*The diagram source is in `architecture-spec.mmd` (Mermaid).*

**Flow:**

1. The user uploads a photo. The system checks the file before doing any work.
2. Docling runs OCR and layout analysis and returns the receipt as Markdown, keeping the lines and table structure.
3. A LangChain chain sends this text to a local LLM in Ollama and asks for structured output that follows the Pydantic schema. If the output is not valid, it tries once more.
4. The system checks the numbers. The result is saved in SQLite with a "needs review" flag if the numbers do not match.
5. The Streamlit dashboard reads from SQLite.

The dotted lines are the two other paths used only for comparison in the evaluation. All models run locally on a laptop GPU (RTX 4050, 6 GB), so there is no API cost. The Gemini API free tier can be used as a backup if a reviewer has no GPU.

## Used technologies

|Technology|Origin|Purpose in the project|
|-|-|-|
|Docling|new|Reads the receipt image: OCR, layout and table detection, output as Markdown|
|Ollama|course|Runs the local LLM (qwen2.5) and the vision model (qwen2.5vl)|
|LangChain|course|Prompt template and structured output from the LLM, retry on invalid output|
|Pydantic|course|Schema for receipts and items, validation of LLM output|
|SQLite|course|Stores the extracted receipts|
|Streamlit|course|Upload page and spending dashboard|
|MLflow (optional)|new|Logs the settings and results of every evaluation run|

**Why Docling is essential:** a receipt is not plain text. Item names, quantities and prices are in columns, and their position on the page tells which price belongs to which item. Docling keeps this layout and turns the image into clean Markdown with lines and tables. Without Docling I would have to build my own OCR plus layout step (for example, Tesseract with my own code to group words into lines and columns). That is exactly what the baseline does, and the evaluation will show how much Docling adds.

## Evaluation plan

**Test set:** the 100 receipts of the CORD test split. I will not look at them while designing prompts; I will use the validation split for that. If I add my own receipts, they will be reported as a separate small test set.

**Metrics:**

* **Field-level F1** for items (name, quantity, price). A field counts as correct if it matches the label after normalisation. This is the standard metric for CORD.
* **Total accuracy:** the share of receipts where the extracted total is exactly right. This is the most important number for a spending tracker.
* **Valid output rate:** the share of receipts where the LLM returns output that passes the Pydantic schema.
* **Sum check quality:** how often the "needs review" flag catches a receipt that really has an error (precision and recall of the flag).

**Baseline and ablation:**

|System|Description|
|-|-|
|Baseline|Tesseract OCR + regular expressions for prices and totals, no LLM|
|Ablation|Vision model only (qwen2.5vl in Ollama), no Docling|
|Main system|Docling + LLM (qwen2.5) + sum check|

I will also compare two LLM sizes (3B and 7B) for the main system to see the trade-off between speed and quality.

**Latency and cost:** I will measure the time per receipt for each step (Docling, LLM, total) and report the median and p95 for every system. Everything runs locally, so the API cost is zero. I will report the GPU and the model sizes so the numbers can be repeated.

**Failure analysis:** I will check at least 20 wrong results by hand, group them by cause (for example, OCR error, wrong column, discount lines, item names on two lines) and describe at least three of them in detail. The metrics are computed by code, not by an LLM judge, so no LLM verdicts need to be checked by hand.

