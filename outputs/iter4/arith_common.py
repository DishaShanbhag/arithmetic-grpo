"""Shared prompt template, answer parser and generation helper.

Imported by BOTH the training notebook and infer.py so the prompt and parser
used for validation, training rewards and the final submission are identical.
Nothing in here performs arithmetic on the question: the answer always comes
from the model's generated text.
"""
import re

import torch
from transformers import GenerationConfig

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128  # competition limit

# Fixed prompt. It depends only on the expression text (never on id or difficulty).
# The worked example is the one printed in the competition overview; it does not
# appear in train/validation/test.
SYSTEM_PROMPT = "You solve integer arithmetic problems. Work step by step, one operation per line. Follow the order of operations: parentheses first, then multiplication, then addition and subtraction. Never multiply two 2-digit numbers in one step: split the first number into tens and ones, multiply the second number by each part, then add the parts. To multiply a number by a 1-digit number or by a multiple of ten, multiply its tens part and its ones digit separately and add them on the same line, like '86 * 7 = 560 + 42 = 602'. To subtract a 2-digit number from a 3- or 4-digit number, subtract it from the last two digits (put a 1 in front of those two digits first if they are smaller), then write the full result, like '4012 - 25: 112 - 25 = 87, so 3987'. In 'a * b - c', if the second partial product is at least c, subtract c from it first and then add the first partial product, like '602 - 25: 102 - 25 = 77, so 577' then '3440 + 577 = 4017'; otherwise add the partial products first and subtract c from the total. The last line must be 'FINAL: ' followed by the integer answer, with nothing after it.\n\nExample\nQuestion: (43 - 17) * 6\n43 - 17 = 26\n26 * 6 = 120 + 36 = 156\nFINAL: 156\n\nExample\nQuestion: 47 * 86 - 25\n47 * 86 = 86 * 40 + 86 * 7\n86 * 40 = 3200 + 240 = 3440\n86 * 7 = 560 + 42 = 602\n602 - 25: 102 - 25 = 77, so 577\n3440 + 577 = 4017\nFINAL: 4017"


def build_prompt(expression: str, tokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {expression}"},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


_FINAL_RE = re.compile(r"FINAL:\s*(-?\d+)")
_STRICT_LAST_LINE = re.compile(r"FINAL:\s*-?\d+")


def parse_answer(text: str):
    """Answer parser used for evaluation and the submission: integer after the LAST 'FINAL:'.
    Returns None if there is no parsable final answer (counted as incorrect)."""
    matches = _FINAL_RE.findall(text)
    return int(matches[-1]) if matches else None


def is_strict_format(text: str) -> bool:
    """True only if the response ends with a separate line 'FINAL: <int>' and contains exactly one 'FINAL:'.
    Used by the training reward so the model learns the exact required output format."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines or text.count("FINAL:") != 1:
        return False
    return _STRICT_LAST_LINE.fullmatch(lines[-1]) is not None


def stop_token_ids(tokenizer):
    ids = []
    for t in ["<|im_end|>", "<|endoftext|>"]:
        i = tokenizer.convert_tokens_to_ids(t)
        if i is not None and i != tokenizer.unk_token_id and i not in ids:
            ids.append(i)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return ids


def clean_generation_defaults(model, tokenizer):
    """Qwen2.5-Instruct ships generation_config with do_sample=True, temperature=0.7, top_p=0.8,
    top_k=20, repetition_penalty=1.1. Reset them so greedy decoding is plain greedy."""
    gc = model.generation_config
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None
    gc.repetition_penalty = 1.0
    gc.pad_token_id = tokenizer.pad_token_id
    gc.eos_token_id = stop_token_ids(tokenizer)
    return model


@torch.no_grad()
def generate(model, tokenizer, prompts, batch_size=64, do_sample=False, temperature=1.0,
             num_return_sequences=1, max_new_tokens=MAX_NEW_TOKENS):
    """Batched generation. Greedy by default (the competition setting).
    Returns len(prompts) * num_return_sequences strings, grouped per prompt."""
    was_training = model.training
    model.eval()
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    kw = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        num_return_sequences=num_return_sequences,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_token_ids(tokenizer),
        use_cache=True,
    )
    if do_sample:
        kw.update(temperature=temperature, top_p=1.0, top_k=0)
    gen_cfg = GenerationConfig(**kw)
    device = next(model.parameters()).device
    outs = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)
        gen = model.generate(**enc, generation_config=gen_cfg)
        new_tokens = gen[:, enc["input_ids"].shape[1]:]
        outs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    tokenizer.padding_side = old_side
    if was_training:
        model.train()
    return outs
