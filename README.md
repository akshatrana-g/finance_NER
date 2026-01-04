# Financial Statement NER & Inference API

Transformer-Based Document Intelligence for Financial Automation

---

## Overview

This project implements a production-style NLP system for extracting structured information from unstructured financial statement text.

It is designed to support financial automation and accounting workflows, where raw documents (income statements, balance sheets, cash flow statements) need to be converted into reliable, machine-readable data.

Unlike simple systems that call external APIs or large language models, this project:

- Trains and evaluates its own Transformer-based models
- Combines machine learning with deterministic finance-aware rules
- Emphasizes robust evaluation, reliability, and explainability

The result is a system that reflects how real financial automation platforms are built.

---

## What the Project Does

The system performs Named Entity Recognition (NER) and span aggregation on financial text to extract:

- ACCOUNT_NAME – Financial line items
- ACCOUNT_VALUE – Numeric values including currency, negatives, magnitudes
- PERIOD – Reporting periods

---

## Example Output

{
"spans": [
{ "type": "ACCOUNT_NAME", "text": "Net Revenue" },
{ "type": "ACCOUNT_VALUE", "text": "1,250,000" },
{ "type": "PERIOD", "text": "Dec 31, 2023" }
],
"latency_ms": 55.4
}

---

## How the System Works

Model training, robust evaluation using held-out and hard test sets, FastAPI inference, finance-aware post-processing, and SQLite logging.

---

## Setup

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

---

## Run

uvicorn app.main:app --reload

---

## Future Improvements

- Table and layout awareness
- Multi-column document support
- Confidence calibration
- Expanded financial entity schema
- Batch and async inference

---

## Why This Matters

This project demonstrates real-world financial NLP engineering with production mindset.
