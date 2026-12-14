"""Exact inference script for the submission.

One greedy completion per question, at most 128 new tokens, fixed prompt (arith_common.SYSTEM_PROMPT),
fixed parser (arith_common.parse_answer). The base model runs in float32 so predictions are reproducible
on any GPU. No arithmetic is computed outside the model.

Usage:
  python infer.py --adapter outputs/final_adapter --questions test.csv --out submission.csv \
                  --sample_submission sample_submission.csv
  python infer.py --adapter outputs/final_adapter --questions validation.csv --out val_preds.csv   # also scores it
  python infer.py --adapter none --questions validation.csv --out base_val_preds.csv            # frozen base model
"""
import argparse
import json

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from arith_common import (MAX_NEW_TOKENS, MODEL_ID, build_prompt, clean_generation_defaults, generate,
                          parse_answer)

# Written only when the model produced no parsable FINAL line. Same placeholder as sample_submission.csv.
# It can never match a real answer (all answers are >= 0), so it is always scored wrong and never
# turns into a "prediction" that did not come from the model.
FALLBACK = -999999


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="path to LoRA adapter dir, or 'none' for the frozen base")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample_submission", default=None)
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--raw_out", default=None, help="optional CSV with full completions")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    if args.adapter.lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    clean_generation_defaults(model, tok)

    df = pd.read_csv(args.questions)
    prompts = [build_prompt(e, tok) for e in df["expression"]]  # depends on the expression only
    completions = generate(model, tok, prompts, batch_size=args.batch_size, do_sample=False,
                           max_new_tokens=MAX_NEW_TOKENS)
    preds = [parse_answer(c) for c in completions]
    n_missing = sum(p is None for p in preds)
    df["completion"] = completions
    df["pred"] = [FALLBACK if p is None else p for p in preds]
    df["parsed"] = [p is not None for p in preds]

    if args.raw_out:
        df.to_csv(args.raw_out, index=False)
    if args.sample_submission:
        sub = pd.read_csv(args.sample_submission)[["id"]].merge(df[["id", "pred"]], on="id", how="left")
        assert sub["pred"].notna().all(), "some sample_submission ids are missing from the questions file"
        sub = sub.rename(columns={"pred": "answer"})
        sub["answer"] = sub["answer"].astype(int)
    else:
        sub = df[["id", "pred"]].rename(columns={"pred": "answer"})
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(sub)} rows, {n_missing} without a parsable FINAL line")

    if "answer" in df.columns:  # labelled split -> report accuracy
        df["correct"] = df["parsed"] & (df["pred"] == df["answer"])
        res = {"overall": round(df["correct"].mean(), 4)}
        res.update({k: round(v, 4) for k, v in df.groupby("difficulty")["correct"].mean().items()})
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
