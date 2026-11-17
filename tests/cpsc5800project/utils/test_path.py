from pathlib import Path

import pytest

from cpsc5800project.utils import path
from cpsc5800project.utils.path import (
    resolve_data_dir,
    resolve_dotenv_file,
    resolve_gqa_dir,
    resolve_gqa_image_file,
    resolve_gqa_images_dir,
    resolve_gqa_questions_files,
    resolve_gqa_scene_graphs_file,
    resolve_results_dir,
    resolve_root_dir,
)


@pytest.fixture
def fake_root(monkeypatch, tmp_path):
    """Point `resolve_root_dir` at a temporary directory, so tests of
    `resolve_results_dir` do not create folders in the real repo."""
    monkeypatch.setattr(path, "resolve_root_dir", lambda: tmp_path)
    return tmp_path


class TestResolveRootDir:
    def test_returns_absolute_path(self):
        assert resolve_root_dir().is_absolute()

    def test_is_repo_root(self):
        root = resolve_root_dir()
        assert (root / "pyproject.toml").is_file()
        assert (root / "src" / "cpsc5800project").is_dir()

    def test_contains_this_test_file(self):
        assert Path(__file__).resolve().is_relative_to(resolve_root_dir())


class TestResolveDotenvFile:
    def test_is_dot_env_in_root(self):
        assert resolve_dotenv_file() == resolve_root_dir() / ".env"

    def test_does_not_create_file(self, fake_root):
        assert resolve_dotenv_file() == fake_root / ".env"
        assert not (fake_root / ".env").exists()


class TestResolveDataDir:
    def test_is_data_in_root(self):
        assert resolve_data_dir() == resolve_root_dir() / "data"

    def test_does_not_create_directory(self, fake_root):
        assert resolve_data_dir() == fake_root / "data"
        assert not (fake_root / "data").exists()


class TestResolveGqaDir:
    def test_is_gqa_in_data_dir(self, fake_root):
        assert resolve_gqa_dir() == fake_root / "data" / "gqa"

    def test_does_not_create_directory(self, fake_root):
        resolve_gqa_dir()
        assert not (fake_root / "data").exists()


class TestResolveGqaSceneGraphsFile:
    @pytest.mark.parametrize("split", ["train", "val"])
    def test_split_file(self, fake_root, split):
        assert (
            resolve_gqa_scene_graphs_file(split)
            == fake_root / "data" / "gqa" / f"{split}_sceneGraphs.json"
        )

    @pytest.mark.parametrize("split", ["test", "testdev", "bogus"])
    def test_invalid_split_raises(self, split):
        with pytest.raises(ValueError, match="train, val"):
            resolve_gqa_scene_graphs_file(split)


class TestResolveGqaQuestionsFiles:
    @pytest.mark.parametrize(
        "split", ["train", "val", "testdev", "test", "challenge"]
    )
    def test_balanced_is_single_file(self, fake_root, split):
        assert resolve_gqa_questions_files(split) == [
            fake_root / "data" / "gqa" / f"{split}_balanced_questions.json"
        ]

    @pytest.mark.parametrize(
        "split", ["val", "testdev", "test", "challenge"]
    )
    def test_all_is_single_file(self, fake_root, split):
        assert resolve_gqa_questions_files(split, balanced=False) == [
            fake_root / "data" / "gqa" / f"{split}_all_questions.json"
        ]

    def test_train_all_has_ten_ordered_shards(self, fake_root):
        shard_dir = fake_root / "data" / "gqa" / "train_all_questions"
        assert resolve_gqa_questions_files("train", balanced=False) == [
            shard_dir / f"train_all_questions_{i}.json" for i in range(10)
        ]

    def test_submission_all_file(self, fake_root):
        assert resolve_gqa_questions_files("submission", balanced=False) == [
            fake_root / "data" / "gqa" / "submission_all_questions.json"
        ]

    def test_submission_balanced_raises(self):
        with pytest.raises(ValueError, match="no balanced file"):
            resolve_gqa_questions_files("submission")

    def test_invalid_split_raises(self):
        with pytest.raises(ValueError, match="Invalid question split"):
            resolve_gqa_questions_files("bogus")

    def test_does_not_create_anything(self, fake_root):
        resolve_gqa_questions_files("train", balanced=False)
        assert not (fake_root / "data").exists()


class TestResolveGqaImages:
    def test_images_dir(self, fake_root):
        assert (
            resolve_gqa_images_dir() == fake_root / "data" / "gqa" / "images"
        )

    def test_image_file(self, fake_root):
        assert (
            resolve_gqa_image_file("2407890")
            == fake_root / "data" / "gqa" / "images" / "2407890.jpg"
        )

    def test_does_not_create_anything(self, fake_root):
        resolve_gqa_image_file("1")
        assert not (fake_root / "data").exists()


class TestResolveResultsDir:
    def test_without_subdirs(self, fake_root):
        result = resolve_results_dir("exp")
        assert result == fake_root / "experiments" / "exp" / "results"
        assert result.is_dir()

    def test_with_subdirs(self, fake_root):
        result = resolve_results_dir("exp", ["a", "b"])
        assert (
            result == fake_root / "experiments" / "exp" / "results" / "a" / "b"
        )
        assert result.is_dir()

    def test_empty_subdirs_is_results_dir(self, fake_root):
        assert (
            resolve_results_dir("exp", [])
            == fake_root / "experiments" / "exp" / "results"
        )

    def test_existing_directory_and_contents_are_kept(self, fake_root):
        existing = fake_root / "experiments" / "exp" / "results"
        existing.mkdir(parents=True)
        (existing / "keep.txt").write_text("x")
        assert resolve_results_dir("exp") == existing
        assert (existing / "keep.txt").read_text() == "x"

    def test_does_not_touch_data_dir(self, fake_root):
        resolve_results_dir("exp", ["a"])
        assert not (fake_root / "data").exists()
