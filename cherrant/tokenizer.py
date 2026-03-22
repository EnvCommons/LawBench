"""Character-level tokenizer for ChERRANT.

Simplified from the original to only support char-level granularity
(no ltp/word-level dependency).
"""

from typing import List, Tuple

from pypinyin import Style, pinyin


def char_tokenize(text: str) -> List[Tuple]:
    """Split text into characters with pinyin annotations.

    Returns list of (char, "unk", [pinyin_list]) tuples,
    matching the format expected by ChERRANT alignment/merger.
    """
    text = "".join(text.split())  # Remove whitespace
    chars = list(text)
    return [
        (char, "unk", pinyin(char, style=Style.NORMAL, heteronym=True)[0])
        for char in chars
    ]
