# app/main.py
import os
import json
import re
from typing import List, Optional

from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session

from app.db import SessionLocal, engine
from app.models import Base, InferenceLog
from app.schema import InferRequest, InferResponse, Entity
from app.ner import NERService

MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/model")

app = FastAPI(title="Financial Statement NER Inference API", version="1.2.0")

# Create DB tables (demo-friendly)
Base.metadata.create_all(bind=engine)

ner_service: Optional[NERService] = None


# --------------------------
# DB Dependency
# --------------------------
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# --------------------------
# Tokenization (demo-friendly)
# --------------------------
def simple_tokenize(text: str) -> List[str]:
    """
    Lightweight tokenizer:
    - numbers with commas: 1,250,000
    - words incl apostrophes: Shareholders'
    - punctuation tokens: , . ( ) etc.
    """
    text = text.strip()
    return re.findall(r"\d[\d,]*\.?\d*|[A-Za-z]+'?[A-Za-z]*|[A-Za-z]+|[^\s]", text)


# --------------------------
# Heuristics (Hybrid ML + rules)
# --------------------------
MONTH_RE = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
DATE_PATTERN = re.compile(
    rf"{MONTH_RE}[a-z]*\s+\d{{1,2}},?\s+\d{{4}}",
    re.IGNORECASE,
)

PERIOD_PREFIX = {
    "for", "the", "year", "quarter", "ended", "as", "of",
    "months", "month", "weeks", "week"
}


def apply_period_heuristics(raw_text: str, entities: List[Entity]) -> List[Entity]:
    """
    If we detect a date pattern in the raw text:
    1) demote common period-prefix words to 'O'
    2) re-label month/day/year tokens as PERIOD
    """
    if not DATE_PATTERN.search(raw_text):
        return entities

    # 1) demote prefix words that often get misclassified as account names
    for e in entities:
        if e.token.lower() in PERIOD_PREFIX and e.label in {"B-ACCOUNT_NAME", "I-ACCOUNT_NAME"}:
            e.label = "O"

    # 2) re-label date-ish tokens to PERIOD
    month_idx = None
    for i, e in enumerate(entities):
        # match "Dec" or "December" etc.
        if re.fullmatch(MONTH_RE, e.token, flags=re.IGNORECASE) or re.fullmatch(rf"{MONTH_RE}[a-z]*", e.token, flags=re.IGNORECASE):
            month_idx = i
            break

    if month_idx is not None:
        entities[month_idx].label = "B-PERIOD"

        # next tokens: day (with optional comma) + year
        for j in range(month_idx + 1, min(month_idx + 4, len(entities))):
            tok = entities[j].token
            if re.fullmatch(r"\d{1,2},?", tok) or re.fullmatch(r"\d{4}", tok):
                entities[j].label = "I-PERIOD"

    return entities


def apply_numeric_heuristics(entities: List[Entity]) -> List[Entity]:
    """
    Force obvious numeric tokens to be ACCOUNT_VALUE,
    BUT never override PERIOD labels.
    """
    for e in entities:
        if e.label in {"B-PERIOD", "I-PERIOD"}:
            continue

        # numeric tokens (including trailing comma like "31,")
        if re.fullmatch(r"\d[\d,]*\.?\d*,?", e.token):
            e.label = "B-ACCOUNT_VALUE"

    return entities


# --------------------------
# Span aggregation (CPA-friendly)
# --------------------------
PUNCT = {",", ".", ":", ";", ")", "]", "}", "%"}
OPEN_PUNCT = {"(", "[", "{"}


def _join_tokens_pretty(tokens: List[str]) -> str:
    """
    Join tokens with finance/doc-friendly spacing:
    - No space before punctuation like ',' '.' ')' etc.
    - No space after opening punctuation like '('
    """
    out = ""
    for i, t in enumerate(tokens):
        if i == 0:
            out = t
            continue

        if t in PUNCT:
            out += t
        elif t in OPEN_PUNCT:
            out += " " + t
        else:
            if out and out[-1] in OPEN_PUNCT:
                out += t
            else:
                out += " " + t
    return out

def format_for_cpa(spans: List[dict]) -> dict:
    label_map = {
        "ACCOUNT_NAME": "Line Item",
        "ACCOUNT_VALUE": "Amount",
        "PERIOD": "Period",
        "SECTION_HEADER": "Section",
    }
    fields = []
    for s in spans:
        fields.append({
            "field": label_map.get(s["type"], s["type"]),
            "value": s["text"],
            "confidence": round(float(s["avg_score"]), 3),
        })
    return {"extracted_fields": fields}

def collapse_entities(entities: List[Entity]) -> List[dict]:
    """
    Convert token-level BIO into merged spans:
    - ACCOUNT_NAME (multi-token)
    - PERIOD (multi-token: "Dec 31, 2023")
    - ACCOUNT_VALUE (single or multi-token numeric)
    """
    merged = []
    current = None

    def flush():
        nonlocal current
        if current:
            current["text"] = _join_tokens_pretty(current["tokens"])
            merged.append(current)
            current = None

    for e in entities:
        label = e.label

        if label == "O":
            flush()
            continue

        if "-" in label:
            bio, etype = label.split("-", 1)
        else:
            bio, etype = label, label

        if bio == "B":
            flush()
            current = {
                "type": etype,
                "tokens": [e.token],
                "avg_score": float(e.score),
            }
        elif bio == "I" and current and current["type"] == etype:
            current["tokens"].append(e.token)
            n = len(current["tokens"])
            current["avg_score"] = (current["avg_score"] * (n - 1) + float(e.score)) / n
        else:
            flush()
            current = {
                "type": etype,
                "tokens": [e.token],
                "avg_score": float(e.score),
            }

    flush()
    return merged


# --------------------------
# Startup
# --------------------------
@app.on_event("startup")
def load_model():
    global ner_service
    if not os.path.isdir(MODEL_DIR):
        raise RuntimeError(
            f"MODEL_DIR not found: {MODEL_DIR}. Train first: python scripts\\train_ner.py"
        )

    ner_service = NERService(MODEL_DIR)

    # Warm-up (reduces first-call latency on CPU)
    try:
        _ = ner_service.infer(["Revenue", "1000"])
    except Exception:
        pass


# --------------------------
# Routes
# --------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest, db: Session = Depends(get_db)):
    """
    Token-level output (for debugging + metrics):
    1) Tokenize
    2) Model inference
    3) Apply heuristics (period + numeric)
    4) Log to SQLite
    """
    assert ner_service is not None

    tokens = simple_tokenize(req.text)
    out = ner_service.infer(tokens)

    entities = [Entity(**p) for p in out["predictions"]]
    latency_ms = float(out["latency_ms"])

    # Hybrid logic
    entities = apply_period_heuristics(req.text, entities)
    entities = apply_numeric_heuristics(entities)

    # Log token-level entities for auditability
    log = InferenceLog(
        input_text=req.text,
        latency_ms=latency_ms,
        predictions_json=json.dumps([e.model_dump() for e in entities], ensure_ascii=False),
    )
    db.add(log)
    db.commit()

    return InferResponse(entities=entities, latency_ms=latency_ms)


@app.get("/infer_spans")
def infer_spans(text: str, db: Session = Depends(get_db)):
    """
    CPA-friendly endpoint: returns merged spans (ACCOUNT_NAME / PERIOD / ACCOUNT_VALUE).
    Example PERIOD span: "Dec 31, 2023"
    """
    assert ner_service is not None

    tokens = simple_tokenize(text)
    out = ner_service.infer(tokens)

    entities = [Entity(**p) for p in out["predictions"]]

    # Hybrid logic
    entities = apply_period_heuristics(text, entities)
    entities = apply_numeric_heuristics(entities)

    spans = collapse_entities(entities)

    # Log spans + tokens (optional but useful)
    log = InferenceLog(
        input_text=text,
        latency_ms=float(out["latency_ms"]),
        predictions_json=json.dumps(
            {"tokens": [e.model_dump() for e in entities], "spans": spans},
            ensure_ascii=False
        ),
    )
    db.add(log)
    db.commit()

    return {
    "spans": spans,
    "cpa_view": format_for_cpa(spans),
    "latency_ms": float(out["latency_ms"])
}



@app.get("/logs/recent")
def recent_logs(limit: int = 10, db: Session = Depends(get_db)):
    rows = (
        db.query(InferenceLog)
        .order_by(InferenceLog.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "created_at": r.created_at.isoformat(),
            "input_text": r.input_text,
            "latency_ms": r.latency_ms,
            "predictions": json.loads(r.predictions_json),
        }
        for r in rows
    ]
# --------------------------

# python .\scripts\train_ner.py
# uvicorn app.main:app --host