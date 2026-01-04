# scripts/train_ner.py
import os
import json
from typing import List, Dict, Any, Tuple
from pathlib import Path

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

# ---------------------------
# Robust paths (no CWD issues)
# ---------------------------
BASE_DIR = Path(__file__).resolve().parents[1]  # project root (financial-ner-inference/)
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_NAME = os.getenv("BASE_MODEL", "bert-base-cased")  # <--- you wanted this
TRAIN_PATH = Path(os.getenv("TRAIN_PATH", str(DATA_DIR / "train.jsonl")))
VALID_PATH = Path(os.getenv("VALID_PATH", str(DATA_DIR / "valid.jsonl")))
TEST_PATH = Path(os.getenv("TEST_PATH", str(DATA_DIR / "test.jsonl")))
OUT_DIR = Path(os.getenv("OUT_DIR", str(ARTIFACTS_DIR / "model_bert_base_cased")))

seqeval = evaluate.load("seqeval")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_label_maps(examples: List[Dict[str, Any]]) -> Tuple[Dict[str, int], Dict[int, str]]:
    labels = sorted({tag for ex in examples for tag in ex["tags"]})
    if not labels:
        raise ValueError("No labels found. Your dataset is empty or missing 'tags'.")
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


def tokenize_and_align_labels(tokenizer, examples, label2id: Dict[str, int]):
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        return_offsets_mapping=False,
    )

    aligned_labels = []
    for b in range(len(examples["tokens"])):
        word_ids = tokenized.word_ids(batch_index=b)
        word_labels = examples["tags"][b]

        label_ids = []
        prev_word_id = None
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            elif word_id != prev_word_id:
                lab = word_labels[word_id]
                if lab not in label2id:
                    raise KeyError(
                        f"Label '{lab}' not found in label2id. "
                        f"Known labels: {sorted(label2id.keys())[:20]}... "
                        f"Example tokens={examples['tokens'][b]}"
                    )
                label_ids.append(label2id[lab])
            else:
                lab = word_labels[word_id]
                if lab not in label2id:
                    raise KeyError(
                        f"Label '{lab}' not found in label2id. "
                        f"Known labels: {sorted(label2id.keys())[:20]}... "
                        f"Example tokens={examples['tokens'][b]}"
                    )
                label_ids.append(label2id[lab])
            prev_word_id = word_id

        aligned_labels.append(label_ids)

    tokenized["labels"] = aligned_labels
    return tokenized


def make_compute_metrics(id2label: Dict[int, str]):
    def compute_metrics(p):
        predictions, labels = p
        predictions = predictions.argmax(axis=-1)

        true_predictions = []
        true_labels = []

        for pred_row, lab_row in zip(predictions, labels):
            row_preds = []
            row_labs = []
            for pred_id, lab_id in zip(pred_row, lab_row):
                if lab_id == -100:
                    continue
                row_preds.append(id2label[int(pred_id)])
                row_labs.append(id2label[int(lab_id)])
            true_predictions.append(row_preds)
            true_labels.append(row_labs)

        results = seqeval.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results.get("overall_precision", 0.0),
            "recall": results.get("overall_recall", 0.0),
            "f1": results.get("overall_f1", 0.0),
            "accuracy": results.get("overall_accuracy", 0.0),
        }

    return compute_metrics


def eval_on_test(tokenizer, model, test_rows: List[Dict[str, Any]]) -> Dict[str, float]:
    ds = Dataset.from_list(test_rows)
    label2id = model.config.label2id
    id2label = model.config.id2label

    tok = ds.map(lambda x: tokenize_and_align_labels(tokenizer, x, label2id), batched=True)

    # seqeval expects lists of label strings per sequence (word-level)
    all_preds, all_refs = [], []

    for ex in tok:
        tokens = ex["tokens"]
        tags = ex["tags"]

        enc = tokenizer(tokens, is_split_into_words=True, return_tensors="pt", truncation=True)
        logits = model(**enc).logits[0]
        pred_ids = logits.argmax(dim=-1).tolist()
        word_ids = enc.word_ids(batch_index=0)

        preds, refs = [], []
        prev_word = None
        for pid, wid in zip(pred_ids, word_ids):
            if wid is None:
                continue
            if wid != prev_word:
                preds.append(id2label[int(pid)])
                refs.append(tags[wid])
            prev_word = wid

        all_preds.append(preds)
        all_refs.append(refs)

    results = seqeval.compute(predictions=all_preds, references=all_refs)
    return {
        "test_precision": float(results.get("overall_precision", 0.0)),
        "test_recall": float(results.get("overall_recall", 0.0)),
        "test_f1": float(results.get("overall_f1", 0.0)),
        "test_accuracy": float(results.get("overall_accuracy", 0.0)),
    }


def main():
    print(f"BASE_MODEL: {MODEL_NAME}")
    print(f"TRAIN_PATH: {TRAIN_PATH}")
    print(f"VALID_PATH: {VALID_PATH}")
    print(f"TEST_PATH : {TEST_PATH}")
    print(f"OUT_DIR   : {OUT_DIR}")

    train_rows = read_jsonl(TRAIN_PATH)
    valid_rows = read_jsonl(VALID_PATH)
    test_rows = read_jsonl(TEST_PATH) if TEST_PATH.exists() else []

    print(f"Loaded rows -> train={len(train_rows)} valid={len(valid_rows)} test={len(test_rows)}")

    # sanity: show label inventory
    all_rows = train_rows + valid_rows + test_rows
    label_set = sorted({t for r in all_rows for t in r["tags"]})
    print(f"Labels ({len(label_set)}): {label_set}")

    if len(train_rows) == 0 or len(valid_rows) == 0:
        raise ValueError("Train/Valid set is empty. Check your data files.")

    label2id, id2label = build_label_maps(all_rows)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = Dataset.from_list(train_rows)
    valid_ds = Dataset.from_list(valid_rows)

    train_tok = train_ds.map(lambda x: tokenize_and_align_labels(tokenizer, x, label2id), batched=True)
    valid_tok = valid_ds.map(lambda x: tokenize_and_align_labels(tokenizer, x, label2id), batched=True)

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    # CPU-friendly defaults for bert-base-cased
    args = TrainingArguments(
        output_dir=str(OUT_DIR),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=5e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=4,
        weight_decay=0.01,
        logging_steps=10,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=valid_tok,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(id2label),
    )

    trainer.train()
    val_metrics = trainer.evaluate()
    print("Validation metrics:", val_metrics)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUT_DIR))
    tokenizer.save_pretrained(str(OUT_DIR))

    with (OUT_DIR / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)

    if test_rows:
        # use best model already loaded in trainer.model
        test_metrics = eval_on_test(tokenizer, trainer.model, test_rows)
        print("Test metrics:", test_metrics)
        with (OUT_DIR / "test_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(test_metrics, f, indent=2)

    print(f"Saved model + tokenizer to: {OUT_DIR}")


if __name__ == "__main__":
    main()
