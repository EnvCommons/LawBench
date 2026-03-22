"""Vendored ChERRANT (Chinese ERRANT) for character-level F0.5 scoring.

Adapted from: https://github.com/open-compass/LawBench/tree/main/evaluation/utils
Original: https://github.com/HillZhang1999/MuCGEC/tree/main/scorers/ChERRANT

Only character-level granularity is supported (no ltp/word-level dependency).
"""

from cherrant.alignment import Alignment, read_cilin, read_confusion
from cherrant.merger import Merger
from cherrant.tokenizer import char_tokenize


# Module-level initialization (loaded once at import time)
_semantic_dict, _semantic_classes = read_cilin()
_confusion_dict = read_confusion()
_alignment = Alignment(_semantic_dict, _confusion_dict, granularity="char")
_merger = Merger(granularity="char")


def extract_edits(original: str, corrected: str) -> set[tuple[int, int, str]]:
    """Extract character-level edits from original → corrected using ChERRANT.

    Returns a set of (src_start, src_end, correction_text) tuples.
    Matches (no-ops) are excluded.
    """
    if original == corrected:
        return set()

    src = char_tokenize(original)
    tgt = char_tokenize(corrected)

    # Align using improved edit distance with semantic/phonetic costs
    align_objs = _alignment(src, tgt)
    if not align_objs:
        return set()

    # Take first (cheapest) alignment
    align_obj = align_objs[0]

    # Merge token-level edits into span-level
    edits = _merger(align_obj, src, tgt)

    # Convert to comparable tuples, excluding matches
    result = set()
    for edit in edits:
        op = edit[0]
        if op == "M":
            continue
        src_start, src_end = edit[1], edit[2]
        tgt_start, tgt_end = edit[3], edit[4]
        tgt_str = "".join(t[0] for t in tgt[tgt_start:tgt_end])
        result.add((src_start, src_end, tgt_str))

    return result


def compute_f05(original: str, prediction: str, reference: str) -> float:
    """Compute F0.5 for a single (original, prediction, reference) triple.

    Extracts character-level edits for both prediction and reference,
    compares edit sets, and returns the F0.5 score.
    """
    hyp_edits = extract_edits(original, prediction)
    ref_edits = extract_edits(original, reference)

    tp = len(hyp_edits & ref_edits)
    fp = len(hyp_edits - ref_edits)
    fn = len(ref_edits - hyp_edits)

    if tp == 0 and fp == 0 and fn == 0:
        return 1.0  # No corrections needed, none made

    precision = float(tp) / (tp + fp) if fp else 1.0
    recall = float(tp) / (tp + fn) if fn else 1.0

    beta_sq = 0.25  # beta = 0.5
    if precision + recall == 0:
        return 0.0
    return (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)
