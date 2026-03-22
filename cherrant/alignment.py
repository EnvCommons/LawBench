"""ChERRANT alignment module — improved edit distance for Chinese.

Vendored from: https://github.com/open-compass/LawBench/tree/main/evaluation/utils/modules
Uses semantic (Cilin thesaurus), confusion set, and character similarity costs
for more accurate Chinese text alignment.
"""

import os
from string import punctuation
from typing import Dict, List, Tuple

import numpy as np

REAL_PATH = os.path.split(os.path.realpath(__file__))[0]
chinese_punct = "！？｡＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—''‛\"\"„‟…‧﹏"
english_punct = punctuation
punct = chinese_punct + english_punct


def check_all_chinese(word):
    return all('\u4e00' <= ch <= '\u9fff' for ch in word)


def read_cilin():
    """Read Cilin (詞林) thesaurus for semantic similarity."""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    lines = open(os.path.join(data_dir, "cilin.txt"), "r", encoding="gbk").read().strip().split("\n")
    semantic_dict = {}
    semantic_classes = {}
    for line in lines:
        code, *words = line.split(" ")
        for word in words:
            semantic_dict[word] = code
        if code in semantic_classes:
            semantic_classes[code] += words
        else:
            semantic_classes[code] = words
    return semantic_dict, semantic_classes


def read_confusion():
    """Read character confusion set for spelling similarity."""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    confusion_dict = {}
    with open(os.path.join(data_dir, "confusion_dict.txt"), "r", encoding="utf-8") as f:
        for line in f:
            li = line.rstrip('\n').split(" ")
            confusion_dict[li[0]] = li[1:]
    return confusion_dict


class Alignment:
    """Align source and target sentences using improved edit distance.

    Uses semantic similarity (Cilin thesaurus), character confusion sets,
    and pinyin similarity for cost computation.
    """

    def __init__(
        self,
        semantic_dict: Dict,
        confusion_dict: Dict,
        granularity: str = "char",
    ) -> None:
        self.insertion_cost = 1
        self.deletion_cost = 1
        self.semantic_dict = semantic_dict
        self.confusion_dict = confusion_dict
        self._open_pos = {}
        self.granularity = granularity
        self.align_seqs = []

    def __call__(
        self,
        src: List[Tuple],
        tgt: List[Tuple],
        verbose: bool = False,
    ):
        cost_matrix, oper_matrix = self.align(src, tgt)
        align_seq = self.get_cheapest_align_seq(oper_matrix)
        return align_seq

    def _get_semantic_class(self, word):
        if word in self.semantic_dict:
            code = self.semantic_dict[word]
            high, mid, low = code[0], code[1], code[2:4]
            return high, mid, low
        else:
            return None

    @staticmethod
    def _get_class_diff(a_class, b_class):
        d = sum(a == b for a, b in zip(a_class, b_class))
        return d

    def _get_semantic_cost(self, a, b):
        a_class = self._get_semantic_class(a)
        b_class = self._get_semantic_class(b)
        if a_class is None or b_class is None:
            return 4
        elif a_class == b_class:
            return 0
        else:
            return 2 * (3 - self._get_class_diff(a_class, b_class))

    def _get_char_cost(self, a, b, pinyin_a, pinyin_b):
        if not (check_all_chinese(a) and check_all_chinese(b)):
            return 0.5
        if len(a) > len(b):
            a, b = b, a
            pinyin_a, pinyin_b = pinyin_b, pinyin_a
        if a == b:
            return 0
        else:
            return self._get_spell_cost(a, b, pinyin_a, pinyin_b)

    def _get_spell_cost(self, a, b, pinyin_a, pinyin_b):
        count = 0
        for i in range(len(a)):
            for j in range(len(b)):
                if (
                    a[i] == b[j]
                    or (set(pinyin_a) & set(pinyin_b))
                    or (b[j] in self.confusion_dict and a[i] in self.confusion_dict[b[j]])
                    or (a[i] in self.confusion_dict and b[j] in self.confusion_dict[a[i]])
                ):
                    count += 1
                    break
        return (len(a) - count) / (len(a) * 2)

    def get_sub_cost(self, a_seg, b_seg):
        if a_seg[0] == b_seg[0]:
            return 0

        # Character-level: use semantic and character similarity
        semantic_cost = self._get_semantic_cost(a_seg[0], b_seg[0]) / 6.0
        if a_seg[0] in punct and b_seg[0] in punct:
            pos_cost = 0.0
        elif a_seg[0] not in punct and b_seg[0] not in punct:
            pos_cost = 0.25
        else:
            pos_cost = 0.499
        char_cost = self._get_char_cost(a_seg[0], b_seg[0], a_seg[2], b_seg[2])
        return semantic_cost + char_cost + pos_cost

    def align(self, src: List[Tuple], tgt: List[Tuple]):
        """DP alignment with custom substitution costs.

        Edit operations: M (match), D (delete), I (insert), S (substitute), T (transpose).
        """
        cost_matrix = np.zeros((len(src) + 1, len(tgt) + 1))
        oper_matrix = np.full((len(src) + 1, len(tgt) + 1), "O", dtype=object)

        for i in range(1, len(src) + 1):
            cost_matrix[i][0] = cost_matrix[i - 1][0] + 1
            oper_matrix[i][0] = ["D"]
        for j in range(1, len(tgt) + 1):
            cost_matrix[0][j] = cost_matrix[0][j - 1] + 1
            oper_matrix[0][j] = ["I"]

        for i in range(len(src)):
            for j in range(len(tgt)):
                if src[i][0] == tgt[j][0]:
                    cost_matrix[i + 1][j + 1] = cost_matrix[i][j]
                    oper_matrix[i + 1][j + 1] = ["M"]
                else:
                    del_cost = cost_matrix[i][j + 1] + self.deletion_cost
                    ins_cost = cost_matrix[i + 1][j] + self.insertion_cost
                    sub_cost = cost_matrix[i][j] + self.get_sub_cost(src[i], tgt[j])

                    # Transposition cost
                    trans_cost = float("inf")
                    k = 1
                    while (
                        i - k >= 0
                        and j - k >= 0
                        and cost_matrix[i - k + 1][j - k + 1]
                        != cost_matrix[i - k][j - k]
                    ):
                        p1 = sorted(a[0] for a in src[i - k : i + 1])
                        p2 = sorted(b[0] for b in tgt[j - k : j + 1])
                        if p1 == p2:
                            trans_cost = cost_matrix[i - k][j - k] + k
                            break
                        k += 1

                    costs = [trans_cost, sub_cost, ins_cost, del_cost]
                    min_cost = min(costs)
                    cost_matrix[i + 1][j + 1] = min_cost

                    for idx, cost in enumerate(costs):
                        if cost == min_cost:
                            if idx == 0:
                                tag = "T" + str(k + 1)
                            elif idx == 1:
                                tag = "S"
                            elif idx == 2:
                                tag = "I"
                            else:
                                tag = "D"
                            if oper_matrix[i + 1][j + 1] == "O":
                                oper_matrix[i + 1][j + 1] = [tag]
                            else:
                                oper_matrix[i + 1][j + 1].append(tag)

        return cost_matrix, oper_matrix

    def _dfs(self, i, j, align_seq_now, oper_matrix, strategy="all"):
        if i + j == 0:
            self.align_seqs.append(align_seq_now)
        else:
            ops = oper_matrix[i][j]
            if strategy != "all":
                ops = ops[:1]
            for op in ops:
                if op in {"M", "S"}:
                    self._dfs(i - 1, j - 1, align_seq_now + [(op, i - 1, i, j - 1, j)], oper_matrix, strategy)
                elif op == "D":
                    self._dfs(i - 1, j, align_seq_now + [(op, i - 1, i, j, j)], oper_matrix, strategy)
                elif op == "I":
                    self._dfs(i, j - 1, align_seq_now + [(op, i, i, j - 1, j)], oper_matrix, strategy)
                else:
                    k = int(op[1:])
                    self._dfs(i - k, j - k, align_seq_now + [(op, i - k, i, j - k, j)], oper_matrix, strategy)

    def get_cheapest_align_seq(self, oper_matrix):
        self.align_seqs = []
        i = oper_matrix.shape[0] - 1
        j = oper_matrix.shape[1] - 1
        if abs(i - j) > 10:
            self._dfs(i, j, [], oper_matrix, "first")
        else:
            self._dfs(i, j, [], oper_matrix, "all")
        final_align_seqs = [seq[::-1] for seq in self.align_seqs]
        return final_align_seqs
