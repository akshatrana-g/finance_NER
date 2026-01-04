from typing import List, Dict, Any
import time

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

torch.set_num_threads(1)
torch.set_grad_enabled(False)


class NERService:
    def __init__(self, model_dir: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir)
        self.model.eval()
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def infer(self, tokens: List[str]) -> Dict[str, Any]:
        start = time.perf_counter()

        enc = self.tokenizer(tokens, is_split_into_words=True, return_tensors="pt", truncation=True)
        logits = self.model(**enc).logits[0]  # [seq, labels]
        probs = torch.softmax(logits, dim=-1)
        pred_ids = torch.argmax(probs, dim=-1).tolist()

        word_ids = enc.word_ids(batch_index=0)

        # Collapse subword predictions to word-level
        preds = []
        prev_word = None
        for token_idx, word_id in enumerate(word_ids):
            if word_id is None:
                continue
            if word_id != prev_word:
                label = self.id2label[int(pred_ids[token_idx])]
                score = float(probs[token_idx, pred_ids[token_idx]].cpu().item())
                preds.append({"token": tokens[word_id], "label": label, "score": score})
            prev_word = word_id

        duration_ms = (time.perf_counter() - start) * 1000.0
        return {"predictions": preds, "latency_ms": duration_ms}
