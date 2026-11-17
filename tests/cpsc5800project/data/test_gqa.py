import math
from collections import Counter

import orjson
import pytest

from cpsc5800project.data import gqa
from cpsc5800project.data.gqa import (
    answer_entropy,
    count_program_steps,
    get_group_labels,
    iter_questions,
    load_scene_graphs,
    tokenize_question,
)


def _write(path, data):
    path.write_bytes(orjson.dumps(data))
    return path


@pytest.fixture
def two_files(tmp_path):
    a = _write(tmp_path / "a.json", {f"a{i}": {"n": i} for i in range(5)})
    b = _write(tmp_path / "b.json", {f"b{i}": {"n": i} for i in range(5)})
    return [a, b]


class TestIterQuestions:
    def test_yields_all_in_file_order(self, two_files):
        ids = [qid for qid, _ in iter_questions(two_files)]
        assert ids == [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)]

    def test_sample_size_limits_count(self, two_files):
        out = list(iter_questions(two_files, sample_size=4))
        assert len(out) == 4
        assert len({qid for qid, _ in out}) == 4

    def test_sample_is_reproducible(self, two_files):
        first = list(iter_questions(two_files, sample_size=3, seed=1))
        second = list(iter_questions(two_files, sample_size=3, seed=1))
        assert first == second

    def test_sample_larger_than_data_yields_all(self, two_files):
        assert len(list(iter_questions(two_files, sample_size=99))) == 10


class TestLoadSceneGraphs:
    def test_reads_split_file(self, monkeypatch, tmp_path):
        file = _write(tmp_path / "g.json", {"1": {"width": 3}})
        monkeypatch.setattr(
            gqa, "resolve_gqa_scene_graphs_file", lambda split: file
        )
        assert load_scene_graphs("val") == {"1": {"width": 3}}


class TestGetGroupLabels:
    def test_reads_groups(self):
        entry = {"groups": {"global": "color", "local": "05-apple_color"}}
        assert get_group_labels(entry) == ("color", "05-apple_color")

    def test_missing_groups(self):
        assert get_group_labels({"group": "x"}) == (None, None)


class TestCountProgramSteps:
    semantic = [
        {"operation": "select"},
        {"operation": "filter"},
        {"operation": "query"},
    ]

    def test_counts_all(self):
        assert count_program_steps(self.semantic) == 3

    def test_excludes_select(self):
        assert count_program_steps(self.semantic, exclude_select=True) == 2


class TestTokenizeQuestion:
    def test_splits_question_mark(self):
        assert tokenize_question("What color is the apple?") == [
            "What",
            "color",
            "is",
            "the",
            "apple",
            "?",
        ]


class TestAnswerEntropy:
    def test_uniform_two_answers_is_one_bit(self):
        assert answer_entropy(Counter(yes=5, no=5)) == pytest.approx(1.0)

    def test_single_answer_is_zero(self):
        assert answer_entropy(Counter(yes=9)) == pytest.approx(0.0)

    def test_empty_is_zero(self):
        assert answer_entropy(Counter()) == 0.0

    def test_four_uniform_is_two_bits(self):
        counts = Counter(a=1, b=1, c=1, d=1)
        assert answer_entropy(counts) == pytest.approx(math.log2(4))
