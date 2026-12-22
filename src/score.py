"""Step 2: score every earnings release two ways.

1. Loughran-McDonald (LM) finance word list: the classic academic baseline.
2. An LLM (Claude) that reads the release and returns structured JSON.

Output: data/scored.parquet
Run with --dict-only to skip the LLM (no API key needed).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pysentiment2 as ps
from tqdm import tqdm

from config import DATA, LLM_MODEL, MAX_CHARS

CACHE = DATA / "llm_cache"
CACHE.mkdir(exist_ok=True)

SYSTEM = """You are an equity analyst reading a company's quarterly earnings press release \
the moment it is published. Judge only from the text provided. Do not use any knowledge of \
how the stock actually traded afterward or of later events.

Return:
- tone: overall management tone, integer from -5 (very negative) to 5 (very positive)
- guidance: whether forward guidance was raised, maintained, lowered, or not given
- results_vs_expectations: whether the release signals results beat, were in line with, \
or missed what the market likely expected (use language like "record", "exceeded", \
"below", "challenging" as clues); "unclear" if you cannot tell
- expected_reaction: your forecast of the stock's reaction over the next week, integer \
from -5 (sharp drop) to 5 (sharp rise)
- rationale: one sentence on the main driver of your forecast"""

SCHEMA = {
    "type": "object",
    "properties": {
        "tone": {"type": "integer"},
        "guidance": {"type": "string", "enum": ["raised", "maintained", "lowered", "none"]},
        "results_vs_expectations": {"type": "string", "enum": ["beat", "inline", "miss", "unclear"]},
        "expected_reaction": {"type": "integer"},
        "rationale": {"type": "string"},
    },
    "required": ["tone", "guidance", "results_vs_expectations", "expected_reaction", "rationale"],
    "additionalProperties": False,
}


# ---------- Dictionary baseline ----------
def lm_scores(texts):
    lm = ps.LM()
    out = []
    for t in tqdm(texts, desc="LM dictionary"):
        tokens = lm.tokenize(t)
        s = lm.get_score(tokens)
        n = max(len(tokens), 1)
        out.append({
            "lm_polarity": float(s["Polarity"]),
            "lm_net_tone": (float(s["Positive"]) - float(s["Negative"])) / n * 100,
        })
    return pd.DataFrame(out)


# ---------- LLM scoring ----------
def llm_score_one(client, accession, ticker, text):
    cache = CACHE / f"{accession}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import anthropic

    try:
        resp = client.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,
            system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{
                "role": "user",
                "content": f"Company ticker: {ticker}\n\nEarnings release (first {MAX_CHARS} characters):\n\n{text[:MAX_CHARS]}",
            }],
        )
    except anthropic.BadRequestError as e:
        return {"error": f"bad request: {e.message}"}
    if resp.stop_reason == "refusal":
        return {"error": "refusal"}
    body = next((b.text for b in resp.content if b.type == "text"), None)
    if body is None:
        return {"error": f"no text (stop_reason={resp.stop_reason})"}
    result = json.loads(body)
    cache.write_text(json.dumps(result))
    return result


def llm_scores(df):
    import anthropic

    client = anthropic.Anthropic(max_retries=5)
    results = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(llm_score_one, client, r.accession, r.ticker, r.text): r.accession
                for r in df.itertuples()}
        for f in tqdm(as_completed(futs), total=len(futs), desc=f"LLM ({LLM_MODEL})"):
            acc = futs[f]
            try:
                results[acc] = f.result()
            except Exception as ex:  # keep going; failures show up as NaN
                results[acc] = {"error": str(ex)}
    out = pd.DataFrame([{"accession": a, **r} for a, r in results.items()])
    errors = out["error"].notna().sum() if "error" in out else 0
    if errors:
        print(f"  {errors} releases failed to score; first error: {out['error'].dropna().iloc[0]}")
    # Map categories to numbers so they can be tested as signals too.
    out["guidance_num"] = out.get("guidance", pd.Series(dtype=str)).map(
        {"raised": 1, "maintained": 0, "none": 0, "lowered": -1})
    out["surprise_num"] = out.get("results_vs_expectations", pd.Series(dtype=str)).map(
        {"beat": 1, "inline": 0, "unclear": 0, "miss": -1})
    for c in ("tone", "expected_reaction"):
        if c in out:
            out[c] = out[c].clip(-5, 5)
    return out


def main():
    df = pd.read_parquet(DATA / "events.parquet")
    df = pd.concat([df.reset_index(drop=True), lm_scores(df["text"])], axis=1)

    if "--dict-only" not in sys.argv:
        llm = llm_scores(df)
        df = df.merge(llm, on="accession", how="left")
        df = df.rename(columns={"tone": "llm_tone", "expected_reaction": "llm_reaction"})
    df.drop(columns=["text"]).to_parquet(DATA / "scored.parquet")
    print(f"Saved {len(df)} scored releases -> data/scored.parquet")


if __name__ == "__main__":
    main()
