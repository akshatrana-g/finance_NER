# scripts/evaluate_on_test.py
import os
import json
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification
import evaluate

MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/model")
TEST_PATH = os.getenv("TEST_PATH", "data/test.jsonl")

seqeval = evaluate.load("seqeval")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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
                label_ids.append(label2id[word_labels[word_id]])
            else:
                label_ids.append(label2id[word_labels[word_id]])
            prev_word_id = word_id

        aligned_labels.append(label_ids)

    tokenized["labels"] = aligned_labels
    return tokenized


def compute_seqeval_metrics(
    pred_logits: np.ndarray,
    labels: np.ndarray,
    id2label: Dict[int, str],
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Returns:
      - overall metrics dict
      - raw seqeval results dict (contains per-entity breakdown)
    """
    pred_ids = pred_logits.argmax(axis=-1)

    true_predictions = []
    true_labels = []

    for pred_row, lab_row in zip(pred_ids, labels):
        row_preds = []
        row_labs = []
        for pid, lid in zip(pred_row, lab_row):
            if lid == -100:
                continue
            row_preds.append(id2label[int(pid)])
            row_labs.append(id2label[int(lid)])
        true_predictions.append(row_preds)
        true_labels.append(row_labs)

    results = seqeval.compute(predictions=true_predictions, references=true_labels)

    overall = {
        "test_precision": float(results.get("overall_precision", 0.0)),
        "test_recall": float(results.get("overall_recall", 0.0)),
        "test_f1": float(results.get("overall_f1", 0.0)),
        "test_accuracy": float(results.get("overall_accuracy", 0.0)),
    }
    return overall, results


def main():
    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(f"Missing test file: {TEST_PATH}. Create data/test.jsonl first.")

    rows = read_jsonl(TEST_PATH)
    ds = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    model.eval()

    label2id = model.config.label2id
    id2label = model.config.id2label

    tok = ds.map(lambda x: tokenize_and_align_labels(tokenizer, x, label2id), batched=True)
    tok.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for ex in tok:
            input_ids = ex["input_ids"].unsqueeze(0)
            attention_mask = ex["attention_mask"].unsqueeze(0)
            labels = ex["labels"].unsqueeze(0)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            all_logits.append(logits.squeeze(0).cpu().numpy())
            all_labels.append(labels.squeeze(0).cpu().numpy())

    # pad to same length for numpy stacking
    max_len = max(x.shape[0] for x in all_logits)
    num_labels = all_logits[0].shape[1]

    def pad_logits(x):
        if x.shape[0] == max_len:
            return x
        pad = np.zeros((max_len - x.shape[0], num_labels), dtype=x.dtype)
        return np.vstack([x, pad])

    def pad_labels(x):
        if x.shape[0] == max_len:
            return x
        pad = np.full((max_len - x.shape[0],), -100, dtype=x.dtype)
        return np.concatenate([x, pad])

    logits_np = np.stack([pad_logits(x) for x in all_logits], axis=0)
    labels_np = np.stack([pad_labels(x) for x in all_labels], axis=0)

    overall_metrics, raw_results = compute_seqeval_metrics(logits_np, labels_np, id2label)

    print("TEST METRICS:", overall_metrics)

    out_path = os.path.join(MODEL_DIR, "test_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(overall_metrics, f, indent=2)

    print(f"Saved test metrics to: {out_path}")

    print("\nEntity breakdown:")
    for k, v in raw_results.items():
        if isinstance(v, dict) and "f1" in v:
            print(f"{k}: precision={v.get('precision'):.4f} recall={v.get('recall'):.4f} f1={v.get('f1'):.4f} support={v.get('number')}")


if __name__ == "__main__":
    main()
