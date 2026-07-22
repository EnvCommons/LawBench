"""LawBench OpenReward Environment.

Chinese legal benchmark with 20 tasks x 500 examples = 10,000 total.
Evaluates LLMs on legal knowledge across 3 cognitive levels:
memorization (2 tasks), understanding (10 tasks), applying (8 tasks).

Paper: https://arxiv.org/abs/2309.16289
Dataset: https://github.com/open-compass/LawBench
"""

import json
import os
import re

from pydantic import BaseModel

from openreward.environments import Environment, JSONObject, Server, TextBlock, ToolOutput, terminal, tool

import scoring
from task_config import TASK_CONFIG, TASK_IDS


# ============================================================
# Module-level data loading
# ============================================================

if os.path.exists("/orwd_data"):
    DATA_DIR = "/orwd_data/zero_shot"
else:
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "zero_shot")

_task_specs: list[JSONObject] = []
_gold_answers: dict[str, str] = {}  # uid -> answer

for _task_id in TASK_IDS:
    _filepath = os.path.join(DATA_DIR, f"{_task_id}.json")
    with open(_filepath, "r", encoding="utf-8") as _f:
        _data = json.load(_f)
    for _idx, _item in enumerate(_data):
        _uid = f"{_task_id}_{_idx}"
        _task_specs.append({
            "id": _uid,
            "task_id": _task_id,
            "instruction": _item["instruction"],
            "question": _item["question"],
        })
        _gold_answers[_uid] = _item["answer"]


# ============================================================
# Environment class
# ============================================================

class SubmitParams(BaseModel, extra="forbid"):
    answer: str


class LawBench(Environment):
    """Chinese legal benchmark environment.

    Single-turn benchmark: agent reads instruction + question, submits answer.
    20 task types with deterministic scoring (no LLM judge).
    """

    def __init__(self, task_spec: JSONObject, secrets: dict[str, str] = {}):
        super().__init__(task_spec)
        self.uid = task_spec["id"]
        self.task_id = task_spec["task_id"]
        self.gold_answer = _gold_answers[self.uid]

    @classmethod
    def list_splits(cls) -> list[str]:
        return ["test"]

    @classmethod
    def list_tasks(cls, split: str) -> list[JSONObject]:
        if split == "test":
            return _task_specs
        return []

    def get_prompt(self) -> list[TextBlock]:
        instruction = self.task_spec["instruction"]
        question = self.task_spec["question"]
        return [TextBlock(type="text", text=f"{instruction}\n\n{question}")]

    @terminal
    @tool
    async def submit(self, params: SubmitParams) -> ToolOutput:
        """Grade the assistant's final message against the gold answer.

        Terminal tool: hidden from the model, which replies with its answer as
        an ordinary message rather than calling a tool. The harness routes that
        message text here for programmatic scoring (ROUGE-L / F1 / accuracy /
        etc. depending on the task). Since this is the environment's only
        tool, the model is given no tools at all.
        """
        reward = self._score(params.answer)
        return ToolOutput(
            blocks=[TextBlock(type="text", text=f"Score: {reward:.4f}")],
            metadata={"reward": reward, "task_id": self.task_id},
            reward=reward,
            finished=True,
        )

    def _score(self, prediction: str) -> float:
        """Score a prediction against the gold answer.

        Dispatches to the appropriate metric based on task_id,
        with task-specific answer extraction matching the original
        LawBench evaluation code.
        """
        task_id = self.task_id
        answer = self.gold_answer
        config = TASK_CONFIG[task_id]
        metric = config["metric"]

        try:
            return self._dispatch_metric(metric, task_id, prediction, answer, config)
        except Exception:
            return 0.0

    def _dispatch_metric(
        self, metric: str, task_id: str, prediction: str, answer: str, config: dict
    ) -> float:
        # ---- ROUGE-L ----
        if metric == "rouge_l":
            ref = answer
            if task_id == "1-1":
                ref = answer.replace("答案:", "")
            return scoring.rouge_l(prediction, ref)

        # ---- Multi-choice accuracy ----
        if metric == "accuracy":
            options = config["options"]
            if task_id == "1-2":
                # "正确答案：X。" -> X at index 5 (full-width colon)
                gold = answer[5]
            elif task_id == "2-2":
                # "争议焦点类别：X。" -> X between index 7 and -1
                gold = answer[7:-1]
                if gold not in options:
                    return 0.0  # dataset imperfection (e.g. "赔偿")
            elif task_id == "2-4":
                # Raw category name, no prefix
                gold = answer
            elif task_id == "2-8":
                # "[正确答案]X<eoa>" -> X at index 6
                gold = answer[6]
            elif task_id == "3-6":
                # "正确答案:X。" -> X at index 5 (half-width colon)
                gold = answer[5]
            else:
                gold = answer
            return scoring.multi_choice_accuracy(prediction, gold, options)

        # ---- Set F1 ----
        if metric == "f1_set":
            options = config["options"]
            if task_id == "2-3":
                # "类别:X、Y。" -> split by "、" between index 3 and -1
                gt_list = answer[3:-1].split("、")
            elif task_id == "2-9":
                # Semicolon-separated event types
                gt_list = answer.split(";")
            else:
                gt_list = answer.split(";")
            gold_set = set(gt_list)
            pred_set = {opt for opt in options if opt in prediction}
            return scoring.f1_set(pred_set, gold_set)

        # ---- Reading comprehension F1 ----
        if metric == "rc_f1":
            ref = answer.replace("回答:", "")
            return scoring.rc_f1(prediction, ref)

        # ---- Information extraction soft F1 ----
        if metric == "ie_soft_f1":
            return scoring.ie_soft_f1(prediction, answer, config["entity_types"])

        # ---- Trigger word extraction soft F1 ----
        if metric == "trigger_soft_f1":
            return scoring.trigger_soft_f1(prediction, answer)

        # ---- Article number F1 ----
        if metric == "f1_article":
            return scoring.f1_article(prediction, answer)

        # ---- Accusation F1 ----
        if metric == "f1_accusation":
            return scoring.f1_accusation(prediction, answer, config["options"])

        # ---- Normalized log distance ----
        if metric == "nlog_distance":
            # Skip dataset imperfections (death penalty, life imprisonment)
            if "死刑" in answer or "无期" in answer:
                return 0.0
            return scoring.nlog_distance(prediction, answer)

        # ---- Accuracy number ----
        if metric == "accuracy_number":
            return scoring.accuracy_number(prediction, answer)

        # ---- F0.5 ChERRANT (document proofreading) ----
        if metric == "f05_cherrant":
            original = self._extract_original_for_proofreading()
            # Clean prediction (match original eval: strip whitespace, truncate)
            pred = re.sub(r"\n|\t", "", prediction)
            ref = re.sub(r"\n|\t", "", answer)
            if len(pred) - len(ref) > 5:
                pred = pred[: len(ref) + 5]
            if len(pred) == 0:
                pred = "无内容"
            return scoring.f05_cherrant(pred, ref, original)

        return 0.0

    def _extract_original_for_proofreading(self) -> str:
        """Extract the original sentence to proofread for task 2-1.

        Searches instruction and question for the '句子：' marker,
        then extracts the sentence text that follows.
        """
        combined = self.task_spec["instruction"] + "\n" + self.task_spec["question"]
        for marker in ["句子：\n", "句子:\n", "句子：", "句子:"]:
            if marker in combined:
                start = combined.index(marker) + len(marker)
                sentence = combined[start:].split("\n")[0]
                return re.sub(r"\n|\t", "", sentence).strip()
        # Fallback: use question directly
        return re.sub(r"\n|\t", "", self.task_spec["question"]).strip()
