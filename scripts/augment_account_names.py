import json
import random
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_IN = BASE_DIR / "data" / "train.jsonl"
TRAIN_OUT = BASE_DIR / "data" / "train_aug.jsonl"

SEED = 42
random.seed(SEED)

ACCOUNT_NAME_PHRASES = [
    ["Net", "Revenue"],
    ["Total", "Revenue"],
    ["Gross", "Profit"],
    ["Operating", "Income"],
    ["Operating", "Expenses"],
    ["Cost", "of", "Goods", "Sold"],
    ["Research", "and", "Development"],
    ["Selling", "General", "and", "Administrative"],
    ["Cash", "and", "Cash", "Equivalents"],
    ["Accounts", "Receivable"],
    ["Accounts", "Payable"],
    ["Total", "Assets"],
    ["Total", "Liabilities"],
    ["Shareholders'", "Equity"],
    ["Income", "Tax", "Expense"],
    ["Depreciation", "and", "Amortization"],
    ["Interest", "Income"],
    ["Interest", "Expense"],
    ["Net", "Income"],
]

# Keep parentheses inside ACCOUNT_NAME sometimes (realistic)
NAME_SUFFIX_VARIANTS = [
    [], ["(", "Loss", ")"], ["(", "Income", ")"], ["(", "Expense", ")"]
]

# Note references should be OUTSIDE account name and tagged O
NOTE_VARIANTS = [
    [], ["Note", "1"], ["Note", "2"], ["Note", "3"], ["See", "Note", "1"]
]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

def fmt_amount():
    base = random.randint(10_000, 9_000_000)
    style = random.choice(["comma", "plain", "decimal", "currency", "paren"])
    if style == "comma":
        return f"{base:,}"
    if style == "plain":
        return str(base)
    if style == "decimal":
        return f"{base:,}.00"
    if style == "currency":
        return f"${base:,}"
    if style == "paren":
        return f"({base:,})"
    return f"{base:,}"

def maybe_period():
    if random.random() < 0.30:
        m = random.choice(MONTHS)
        d = f"{random.randint(1,28)},"
        y = str(random.choice([2021,2022,2023,2024,2025]))
        return ["For","the","year","ended", m, d, y], ["O","O","O","O","B-PERIOD","I-PERIOD","I-PERIOD"]
    return [], []

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def make_example():
    phrase = random.choice(ACCOUNT_NAME_PHRASES)
    suffix = random.choice(NAME_SUFFIX_VARIANTS)

    # Account name span tokens (ONLY)
    acc_tokens = phrase + suffix
    acc_tags = ["B-ACCOUNT_NAME"] + ["I-ACCOUNT_NAME"] * (len(acc_tokens) - 1)

    # Optional note ref OUTSIDE span
    note_tokens = random.choice(NOTE_VARIANTS)
    note_tags = ["O"] * len(note_tokens)

    amount = fmt_amount()

    period_tokens, period_tags = maybe_period()

    tokens = acc_tokens + note_tokens + [amount] + period_tokens
    tags = acc_tags + note_tags + ["B-ACCOUNT_VALUE"] + period_tags

    return tokens, tags

def main(n_new: int = 400):
    if not TRAIN_IN.exists():
        raise FileNotFoundError(f"Missing {TRAIN_IN}")

    base_rows = read_jsonl(TRAIN_IN)

    aug_rows = []
    for i in range(n_new):
        tokens, tags = make_example()
        aug_rows.append({
            "id": f"aug2-{i+1}-{uuid.uuid4().hex[:6]}",
            "tokens": tokens,
            "tags": tags
        })

    out_rows = base_rows + aug_rows
    write_jsonl(TRAIN_OUT, out_rows)

    print(f"Base train rows: {len(base_rows)}")
    print(f"Augmented rows added: {len(aug_rows)}")
    print(f"✅ Wrote: {TRAIN_OUT} (total {len(out_rows)})")

if __name__ == "__main__":
    main()
