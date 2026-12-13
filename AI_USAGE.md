# AI Usage

I used Claude (Anthropic) via the Claude Code desktop app as a development assistant while building and iterating on this project. I drove the overall architecture, technical decisions, and validation workflow, using Claude to speed up drafting, scaffolding, and repetitive execution.

## What I Did Myself

- **Architecture & Scope:** Defined the project scope, selected the dataset, designed the evaluation methodology, and shaped the hybrid pipeline architecture.
- **Hands-On Testing & Iteration:** Executed the pipeline, inspected outputs on real receipts, diagnosed failure modes by hand, and decided which changes to make.
- **Quality Assurance & Delivery:** Reviewed code before committing, asked targeted questions on unfamiliar or subtle parts, and recorded the demo video.

## Where AI Assisted

- **Initial Scaffolding & Drafting:** Helped brainstorm early ideas, draft the initial specification, and write first versions of the project structure, documentation (`README.md`, `DATA.md`), and evaluation notes (`EVALUATION.md`).
- **Implementation & Environment Setup:** Assisted in setting up the Python 3.12 virtual environment and Ollama workflow, and drafted initial implementations of core modules (Docling + LLM pipeline, number normalization, sum verification, SQLite storage, CLI, Streamlit interface, and unit tests).
- **Iterative Tuning & Evaluation:** Helped run evaluation scripts, group error patterns, and refine validation-split accuracy (OCR configurations, line reconstruction, prompt wording, and hybrid logic) based on my findings.

## Verification & Third-Party Models

- **Verification:** Every module is either covered by unit tests or tested directly against real receipts from the validation split, and all changes were manually reviewed prior to committing.
- **Models Used:** Third-party models integrated into the system, including **Gemma 3** and **Qwen2.5** via Ollama, as well as **EasyOCR** models via Docling, are documented in the [README](README.md#third-party-models-and-data).
