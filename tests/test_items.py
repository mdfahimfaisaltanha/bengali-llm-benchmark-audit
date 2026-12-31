"""Offline tests for the item converters and perturbations. Run: python3 -m pytest tests"""
import importlib.util
import json
import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import benchmarks as b


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), os.path.join(ROOT, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


perturb = load_script("04_perturb.py")
BOOLQ = {"passage": "ঢাকা বাংলাদেশের রাজধানী।", "question": "ঢাকা কি রাজধানী?", "answer": "yes"}


def test_boolq_uses_the_pilot_text_format():
    item = b.from_boolq(7, BOOLQ)
    assert (item["id"], item["options"], item["answer_idx"]) == (7, [b.YES, b.NO], 0)
    assert json.loads(item["text"]) == {"passage": BOOLQ["passage"], "question": BOOLQ["question"]}
    assert b.from_boolq(0, {**BOOLQ, "answer": "no"})["answer_idx"] == 1


def test_boolq_rejects_an_unknown_answer():
    with pytest.raises(ValueError):
        b.from_boolq(0, {**BOOLQ, "answer": "maybe"})


def test_multiple_choice_converters_find_the_right_answer():
    piqa = b.from_piqa(0, {"goal": "g", "sol1": "one", "sol2": "two", "label": 1})
    choices = b.from_choices(0, {"question_stem": "q", "answerKey": "C",
                                 "choices": {"text": ["p", "q", "r"], "label": ["A", "B", "C"]}})
    mmlu = b.from_mmlu(0, {"id": "x-1", "question": "q", "options": ["p", "q", "r", "s"], "answer": "D"})
    assert [i["options"][i["answer_idx"]] for i in (piqa, choices, mmlu)] == ["two", "r", "s"]


def test_reorder_keeps_the_correct_answer_and_updates_the_text():
    item = b.mcq_item(0, "q", ["p", "q", "r", "s"], 2)
    random.seed(b.SEED)
    for _ in range(50):
        new = perturb.reorder(item)
        assert new["options"][new["answer_idx"]] == "r"
        assert sorted(new["options"]) == sorted(item["options"])
        assert new["text"] == b.mcq_item(0, "q", new["options"], new["answer_idx"])["text"]


def test_reorder_refuses_yes_no_items():
    with pytest.raises(SystemExit):
        perturb.reorder(b.from_boolq(0, BOOLQ))


def test_distractor_goes_before_the_passage_as_in_the_pilot():
    new = perturb.distractor(b.from_boolq(0, BOOLQ))
    assert new["passage"] == f"{perturb.DISTRACTORS_BN[0]} {BOOLQ['passage']}"
    assert new["question"] == BOOLQ["question"]
    assert json.loads(new["text"])["passage"] == new["passage"]
