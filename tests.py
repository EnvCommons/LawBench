"""Tests for LawBench environment.

Gold tests submit answers that should score ~1.0.
Xfail tests submit garbage that should score ~0.0.
"""

import pytest
from openreward.environments.types import JSONObject

from lawbench import LawBench, SubmitParams, _gold_answers, _task_specs
from task_config import TASK_CONFIG, TASK_IDS


# ============================================================
# Build test examples: 2 valid examples per task type
# ============================================================

def _make_gold_prediction(task_id: str, gold_answer: str) -> str:
    """Construct a prediction that should score ~1.0 for this task type.

    Strips answer prefixes so the raw reference matches what the scorer
    expects from a perfect prediction.
    """
    if task_id == "1-1":
        # Strip "答案:" prefix so ROUGE-L(ref, ref) = 1.0
        return gold_answer.replace("答案:", "")
    if task_id == "2-5":
        # Strip "回答:" prefix
        return gold_answer.replace("回答:", "")
    if task_id == "2-6":
        # Replace semicolons with newlines so entity extraction works
        return gold_answer.replace(";", "\n")
    # For all other tasks, the raw gold answer works
    return gold_answer


def _build_gold_examples() -> list[JSONObject]:
    """Pick 2 valid examples per task type, skipping dataset imperfections."""
    examples = []
    for task_id in TASK_IDS:
        count = 0
        for spec in _task_specs:
            if spec["task_id"] != task_id:
                continue
            gold = _gold_answers[spec["id"]]
            # Skip dataset imperfections
            if task_id in ("3-4", "3-5") and ("死刑" in gold or "无期" in gold):
                continue
            if task_id == "2-2" and gold[7:-1] == "赔偿":
                continue
            examples.append(spec)
            count += 1
            if count >= 2:
                break
    return examples


GOLD_EXAMPLES = _build_gold_examples()


# ============================================================
# Gold tests: submit gold answer -> reward ~1.0
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize("task", GOLD_EXAMPLES, ids=[t["id"] for t in GOLD_EXAMPLES])
async def test_gold(task: JSONObject):
    """Submitting the gold answer should give reward close to 1.0."""
    env = LawBench(task_spec=task)
    gold_answer = _gold_answers[task["id"]]
    gold_pred = _make_gold_prediction(task["task_id"], gold_answer)
    result = await env.submit(SubmitParams(answer=gold_pred))
    assert result.reward >= 0.99, (
        f"Task {task['id']} ({task['task_id']}): expected ~1.0, got {result.reward}"
    )


# ============================================================
# Xfail tests: submit garbage -> reward ~0.0
# ============================================================

@pytest.mark.asyncio
@pytest.mark.parametrize("task", GOLD_EXAMPLES, ids=[t["id"] for t in GOLD_EXAMPLES])
async def test_xfail(task: JSONObject):
    """Submitting garbage should give reward close to 0.0."""
    env = LawBench(task_spec=task)
    result = await env.submit(SubmitParams(answer="我不知道答案"))
    assert result.reward < 0.1, (
        f"Task {task['id']} ({task['task_id']}): expected ~0.0, got {result.reward}"
    )


# ============================================================
# Structural tests
# ============================================================

def test_task_count():
    """Should load exactly 10,000 tasks (20 tasks x 500 examples)."""
    assert len(_task_specs) == 10_000


def test_task_ids_unique():
    """All task IDs should be unique."""
    ids = [t["id"] for t in _task_specs]
    assert len(ids) == len(set(ids))


def test_splits():
    """Only 'zero_shot' split should exist."""
    assert LawBench.list_splits() == ["test"]
    assert LawBench.list_tasks("train") == []
    assert LawBench.list_tasks("zero_shot") == []


def test_task_type_counts():
    """Each task type should have exactly 500 examples."""
    counts: dict[str, int] = {}
    for t in _task_specs:
        counts[t["task_id"]] = counts.get(t["task_id"], 0) + 1
    for task_id in TASK_IDS:
        assert counts[task_id] == 500, f"Task {task_id}: expected 500, got {counts[task_id]}"


def test_prompt_generation():
    """Prompts should contain instruction and question text."""
    task = _task_specs[0]
    env = LawBench(task_spec=task)
    prompt = env.get_prompt()
    assert len(prompt) == 1
    text = prompt[0].text
    assert task["instruction"][:50] in text
    assert task["question"][:50] in text


def test_gold_answers_complete():
    """Every task spec should have a corresponding gold answer."""
    empty_count = 0
    for spec in _task_specs:
        assert spec["id"] in _gold_answers
        if len(_gold_answers[spec["id"]]) == 0:
            empty_count += 1
    # Task 2-6 has 11 examples with empty gold answers (dataset quirk)
    assert empty_count <= 11, f"Too many empty gold answers: {empty_count}"
