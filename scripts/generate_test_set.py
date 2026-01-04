import json
import random
import uuid
from pathlib import Path

OUT_PATH = Path("data/test.jsonl")
N = 1500
SEED = 42

random.seed(SEED)

ACCOUNT_NAMES = [
    ["Revenue"],
    ["Net", "Revenue"],
    ["Total", "Revenue"],
    ["Cost", "of", "Goods", "Sold"],
    ["Operating", "Expenses"],
    ["Research", "and", "Development"],
    ["Selling", "General", "and", "Administrative"],
    ["Interest", "Income"],
    ["Interest", "Expense"],
    ["Net", "Income"],
    ["Gross", "Profit"],
    ["Total", "Assets"],
    ["Total", "Liabilities"],
    ["Shareholders'", "Equity"],
    ["Cash", "and", "Cash", "Equivalents"],
    ["Accounts", "Receivable"],
    ["Inventory"],
    ["Property", "Plant", "and", "Equipment"],
    ["Accounts", "Payable"],
    ["Short-term", "Debt"],
    ["Long-term", "Debt"],
    ["Retained", "Earnings"],
]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

NOISE_LINES = [
    (["Unaudited"], ["O"]),
    (["All", "amounts", "in", "USD"], ["O","O","O","O"]),
    (["See", "accompanying", "notes"], ["O","O","O"]),
    (["For","the","year","ended"], ["O","O","O","O"]),
    (["In","thousands"], ["O","O"]),
]

def fmt_amount():
    # produce finance-like numeric formats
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

def make_account_line():
    name = random.choice(ACCOUNT_NAMES)
    amt = fmt_amount()

    tokens = name + [amt]
    tags = ["B-ACCOUNT_NAME"] + ["I-ACCOUNT_NAME"]*(len(name)-1) + ["B-ACCOUNT_VALUE"]
    return tokens, tags

def make_period_line():
    # Example: For the year ended Dec 31, 2023
    month = random.choice(MONTHS)
    day = f"{random.randint(1,28)},"
    year = str(random.choice([2021,2022,2023,2024,2025]))

    prefix_type = random.choice(["year", "quarter", "asof"])
    if prefix_type == "year":
        tokens = ["For","the","year","ended",month,day,year]
        tags   = ["O","O","O","O","B-PERIOD","I-PERIOD","I-PERIOD"]
    elif prefix_type == "quarter":
        tokens = ["For","the","quarter","ended",month,day,year]
        tags   = ["O","O","O","O","B-PERIOD","I-PERIOD","I-PERIOD"]
    else:
        tokens = ["As","of",month,day,year]
        tags   = ["O","O","B-PERIOD","I-PERIOD","I-PERIOD"]
    return tokens, tags

def make_mixed_line():
    # Example: Revenue 1,250,000 For the year ended Dec 31, 2023
    acct_tokens, acct_tags = make_account_line()
    period_tokens, period_tags = make_period_line()

    tokens = acct_tokens + period_tokens
    tags = acct_tags + period_tags
    return tokens, tags

def make_noise_line():
    tokens, tags = random.choice(NOISE_LINES)
    return tokens, tags

def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Weighted composition: more realistic difficulty
    # account-only 45%, period-only 20%, mixed 25%, noise 10%
    choices = (
        ["account"] * 45 +
        ["period"] * 20 +
        ["mixed"] * 25 +
        ["noise"] * 10
    )

    rows = []
    for i in range(N):
        kind = random.choice(choices)
        if kind == "account":
            tokens, tags = make_account_line()
        elif kind == "period":
            tokens, tags = make_period_line()
        elif kind == "mixed":
            tokens, tags = make_mixed_line()
        else:
            tokens, tags = make_noise_line()

        rows.append({
            "id": f"t{i+1}-{uuid.uuid4().hex[:6]}",
            "tokens": tokens,
            "tags": tags
        })

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {N} test examples to {OUT_PATH}")

if __name__ == "__main__":
    main()
