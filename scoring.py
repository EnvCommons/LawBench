"""Scoring metrics for LawBench tasks.

Implements all 11 metric functions used across the 20 LawBench tasks.
Each function scores a single prediction against a gold reference,
returning a float in [0, 1].

Reference: https://github.com/open-compass/LawBench/tree/main/evaluation
"""

import math
import re
from collections import Counter

import cn2an
import jieba
from rouge_chinese import Rouge


# ============================================================
# Character-level F1 (from CAIL-2021 CJRCEvaluator)
# Used by: rc_f1, ie_soft_f1, trigger_soft_f1
# ============================================================

def _normalize_answer(s: str) -> str:
    """Lower text and remove punctuation."""
    return "".join(ch for ch in s if ch.isdigit() or ch.isalpha()).lower()


def _get_tokens(s: str) -> list[str]:
    """Tokenize to character list after normalization."""
    if not s:
        return []
    return list(_normalize_answer(s))


def char_f1(a_gold: str, a_pred: str) -> float:
    """Character-level token-overlap F1 (CJRC evaluator)."""
    gold_toks = _get_tokens(a_gold)
    pred_toks = _get_tokens(a_pred)
    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


# ============================================================
# ROUGE-L (tasks 1-1, 2-7, 3-2, 3-8)
# ============================================================

def rouge_l(pred: str, ref: str) -> float:
    """Compute ROUGE-L F-score using jieba tokenization."""
    hyp = " ".join(jieba.cut(pred))
    if not hyp.strip():
        hyp = "无内容"
    ref_tok = " ".join(jieba.cut(ref))
    scores = Rouge().get_scores(hyp, ref_tok)
    return scores[0]["rouge-l"]["f"]


# ============================================================
# Multi-choice accuracy (tasks 1-2, 2-2, 2-4, 2-8, 3-6)
# ============================================================

def multi_choice_accuracy(pred: str, answer_token: str, option_list: list[str]) -> float:
    """Prediction is correct iff answer_token is present and no other option is.

    Matches the original LawBench multi_choice_judge logic exactly:
    count presence (not frequency) of each option, require answer_token
    to be the only detected option.
    """
    count_dict = {}
    for option in option_list:
        count_dict[option] = 1 if option in pred else 0

    if sum(count_dict.values()) == 0:
        return 0.0  # abstention
    if count_dict[answer_token] == 1 and sum(count_dict.values()) == 1:
        return 1.0
    return 0.0


# ============================================================
# Set F1 (tasks 2-3, 2-9, 3-1, 3-3)
# ============================================================

def f1_set(pred_set: set, gold_set: set) -> float:
    """Compute F1 between two sets."""
    if len(pred_set) == 0 and len(gold_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(gold_set) == 0:
        return 0.0
    precision = len(pred_set & gold_set) / len(pred_set)
    recall = len(pred_set & gold_set) / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ============================================================
# RC F1 (task 2-5)
# ============================================================

def rc_f1(pred: str, ref: str) -> float:
    """Reading comprehension char-level F1."""
    return char_f1(ref, pred)


# ============================================================
# IE soft F1 (task 2-6)
# ============================================================

def _extract_entities_ref(ref: str) -> dict[str, str]:
    """Parse reference entity string: 'type:value;type:value;...'"""
    outputs = {}
    if not ref.strip():
        return outputs
    for seg in ref.split(";"):
        parts = seg.split(":")
        if len(parts) >= 2:
            outputs[parts[0]] = parts[1]
    return outputs


def _extract_entities_pred(pred: str, entity_types: set[str]) -> dict[str, str]:
    """Extract entity type:value pairs from prediction text.

    For each known entity type, searches for occurrences in the prediction
    followed by ':' or '：', then extracts the value until whitespace/newline.
    """
    outputs = {}
    for etype in entity_types:
        for m in re.finditer(re.escape(etype), pred):
            end = m.end()
            if end >= len(pred) - 2:
                continue
            if pred[end] in (":", "："):
                einstance = re.split(r"\n| ", pred[end + 1:].strip())[0].strip()
                if einstance not in ("无", "未提及"):
                    outputs[etype] = einstance
    return outputs


def ie_soft_f1(pred: str, ref: str, entity_types: set[str]) -> float:
    """Information extraction soft F1 with per-entity char F1."""
    h = _extract_entities_pred(pred, entity_types)
    r = _extract_entities_ref(ref)
    if not r:
        return 1.0 if not h else 0.0
    if not h:
        return 0.0
    intersected = [char_f1(r[etype], einstance) for etype, einstance in h.items() if etype in r]
    prec = sum(intersected) / len(h) if len(h) > 0 else 0.0
    rec = sum(intersected) / len(r) if len(r) > 0 else 0.0
    return 2 * prec * rec / (prec + rec + 1e-10)


# ============================================================
# Trigger soft F1 (task 2-10)
# ============================================================

def trigger_soft_f1(pred: str, ref: str) -> float:
    """Trigger word extraction soft F1.

    Splits both strings by semicolon, pairs them positionally (zip),
    computes char F1 per pair, then computes precision/recall/F1.
    """
    answers = ref.split(";")
    predictions = pred.split(";")
    intersected = [char_f1(r, h) for r, h in zip(answers, predictions)]
    prec = sum(intersected) / len(predictions) if len(predictions) > 0 else 0.0
    rec = sum(intersected) / len(answers) if len(answers) > 0 else 0.0
    return 2 * prec * rec / (prec + rec + 1e-10)


# ============================================================
# Article F1 (task 3-1)
# ============================================================

def _replace_match(match):
    return match.group(1)


def f1_article(pred: str, ref: str) -> float:
    """Article number prediction F1.

    Parses ref format 'law条:刑法第X、Y条' into a set of article numbers.
    Parses prediction by splitting on '、', extracting article numbers
    via cn2an conversion and digit extraction.
    """
    # Parse reference: strip "法条:刑法第" and "条", split by "、"
    ref_clean = ref.replace("法条:刑法第", "").replace("条", "")
    ref_nums = set()
    for part in ref_clean.split("、"):
        part = part.strip()
        if part.isdigit():
            ref_nums.add(int(part))

    # Parse prediction
    pred_chunks = pred.split("、")
    pred_nums = set()
    for chunk in pred_chunks:
        chunk = chunk.replace("万元", "元")
        # Remove clause references (第X款)
        chunk = re.sub(r"第(.*?)款", "", chunk)
        # Extract article number from 第X条 patterns
        chunk = re.sub(r"第(.*?)条", _replace_match, chunk)
        try:
            chunk = cn2an.transform(chunk, "cn2an")
        except Exception:
            pass
        numbers = re.findall(r"\d+", chunk)
        if not numbers:
            continue
        # Only take the first number from each chunk
        pred_nums.add(int(numbers[0]))

    return f1_set(pred_nums, ref_nums)


# ============================================================
# Accusation F1 (task 3-3)
# ============================================================

def f1_accusation(pred: str, ref: str, accusation_list: list[str]) -> float:
    """Charge prediction F1 against fixed accusation type list.

    Parses ref format '罪名:X;Y' into gold set.
    Scans prediction for all 189 accusation types to build pred set.
    """
    ref_clean = ref.replace("罪名:", "")
    gold_set = set(ref_clean.split(";"))

    pred_set = set()
    for option in accusation_list:
        if option in pred:
            pred_set.add(option)

    return f1_set(pred_set, gold_set)


# ============================================================
# Normalized log distance (tasks 3-4, 3-5)
# ============================================================

def nlog_distance(pred: str, ref: str) -> float:
    """Normalized log-distance for prison term prediction.

    Parses month counts from both ref and pred (with cn2an conversion),
    computes |log(gold+1) - log(pred+1)|, normalizes by log(216).
    """
    # Parse reference months: "刑期:X个月"
    ref_clean = ref.replace("刑期:", "").replace("个月", "")
    answer_months = int(ref_clean)

    # Parse prediction months
    try:
        pred_converted = cn2an.transform(pred, "cn2an")
    except Exception:
        pred_converted = pred

    # Try months first (X个月), then (X月), then years (X年)
    month_matches = re.findall(r"\d+个月", pred_converted)
    month_matches = [int(m.replace("个月", "")) for m in month_matches]
    month_matches2 = re.findall(r"\d+月", pred_converted)
    month_matches2 = [int(m.replace("月", "")) for m in month_matches2]
    month_matches.extend(month_matches2)
    year_matches = re.findall(r"\d+年", pred_converted)
    year_matches = [int(m.replace("年", "")) for m in year_matches]

    pred_months = -1
    if len(month_matches) > 0:
        pred_months = month_matches[0]
    elif len(year_matches) > 0:
        pred_months = year_matches[0] * 12

    if pred_months != -1:
        log_dist = abs(math.log(answer_months + 1) - math.log(pred_months + 1))
    else:
        log_dist = math.log(216)

    score = (math.log(216) - log_dist) / math.log(216)
    return max(0.0, score)


# ============================================================
# Accuracy number (task 3-7)
# ============================================================

def accuracy_number(pred: str, ref: str) -> float:
    """Check if gold amount appears in prediction digits.

    Parses ref format '上文涉及到的犯罪金额:X元。' and extracts the amount.
    Extracts all digit sequences from prediction and checks for match.
    """
    ref_clean = ref.replace("上文涉及到的犯罪金额:", "").replace("元。", "")
    answer_val = float(ref_clean)

    pred_digits = re.findall(r"\d+\.?\d*", pred)
    pred_vals = [float(d) for d in pred_digits]

    return 1.0 if answer_val in pred_vals else 0.0


# ============================================================
# F0.5 ChERRANT (task 2-1)
# Uses vendored ChERRANT with semantic/phonetic alignment costs
# ============================================================

def f05_cherrant(pred: str, ref: str, original: str) -> float:
    """Compute F0.5 using ChERRANT character-level edit comparison.

    Uses the full ChERRANT pipeline: improved edit distance alignment
    (with Cilin semantic costs, confusion sets, pinyin similarity),
    span-level edit merging with transposition detection, then
    compares hypothesis vs reference edit sets.
    """
    from cherrant import compute_f05
    return compute_f05(original, pred, ref)
