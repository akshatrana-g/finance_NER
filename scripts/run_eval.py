import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification
import evaluate

MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/model")
VALID_PATH = os.getenv("VALID_PATH", "data/valid.jsonl")

seqeval = evaluate.load("seqeval")

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def main():
    rows = read_jsonl(VALID_PATH)
    ds = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    model.eval()

    id2label = model.config.id2label

    all_preds, all_refs = [], []

    for ex in ds:
        tokens = ex["tokens"]
        tags = ex["tags"]

        enc = tokenizer(tokens, is_split_into_words=True, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = model(**enc).logits[0]

        pred_ids = torch.argmax(logits, dim=-1).tolist()
        word_ids = enc.word_ids(batch_index=0)

        pred_labels = []
        ref_labels = []

        prev_word = None
        for pid, wid in zip(pred_ids, word_ids):
            if wid is None:
                continue
            if wid != prev_word:
                pred_labels.append(id2label[int(pid)])
                ref_labels.append(tags[wid])
            prev_word = wid

        all_preds.append(pred_labels)
        all_refs.append(ref_labels)

    results = seqeval.compute(predictions=all_preds, references=all_refs)
    print(results)

if __name__ == "__main__":
    main()
