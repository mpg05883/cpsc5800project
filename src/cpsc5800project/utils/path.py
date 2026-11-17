"""File path resolving utilities."""

from pathlib import Path


def resolve_root_dir() -> Path:
    """Resolve the path to the project's root directory.

    Returns:
        Path: The path to the project's root directory.
    """
    return Path(__file__).resolve().parent.parent.parent.parent


def resolve_dotenv_file() -> Path:
    """Resolve the path to the project's .env file.

    Returns:
        Path: The path to the project's .env file.
    """
    return resolve_root_dir() / ".env"


def resolve_data_dir() -> Path:
    """Resolve the path to the project's data directory.

    Returns:
        Path: The path to the project's data directory.
    """
    return resolve_root_dir() / "data"


GQA_SCENE_GRAPH_SPLITS = ("train", "val")
GQA_QUESTION_SPLITS = (
    "train",
    "val",
    "testdev",
    "test",
    "challenge",
    "submission",
)
GQA_TRAIN_ALL_SHARDS = 10


def resolve_gqa_dir() -> Path:
    """Resolve the path to the GQA dataset directory.

    Returns:
        Path: The path to `data/gqa` in the project's root directory.
    """
    return resolve_data_dir() / "gqa"


def resolve_gqa_scene_graphs_file(split: str) -> Path:
    """Resolve the path to the GQA scene graphs file for a split.

    Args:
        split (str): The split name. Must be "train" or "val". The test
            scene graphs are hidden and not released.

    Returns:
        Path: The path to `<split>_sceneGraphs.json`.

    Raises:
        ValueError: If the split has no released scene graphs.
    """
    if split not in GQA_SCENE_GRAPH_SPLITS:
        raise ValueError(
            f"Invalid scene graph split {split!r}. "
            f"Valid splits: {', '.join(GQA_SCENE_GRAPH_SPLITS)}."
        )
    return resolve_gqa_dir() / f"{split}_sceneGraphs.json"


def resolve_gqa_questions_files(
    split: str, balanced: bool = True
) -> list[Path]:
    """Resolve the paths to the GQA question files for a split.

    The train split of the all-questions set is sharded into 10 files. Every
    other split is a single file.

    Args:
        split (str): The split name. Must be one of "train", "val",
            "testdev", "test", "challenge", or "submission".
        balanced (bool): If True, resolve the balanced questions. If False,
            resolve the all-questions set. Defaults to True.

    Returns:
        list[Path]: The paths to the question files, in shard order. The
            list has one path unless the split is "train" and `balanced` is
            False.

    Raises:
        ValueError: If the split is invalid, or if the split is
            "submission" and `balanced` is True (no balanced file).
    """
    if split not in GQA_QUESTION_SPLITS:
        raise ValueError(
            f"Invalid question split {split!r}. "
            f"Valid splits: {', '.join(GQA_QUESTION_SPLITS)}."
        )
    gqa_dir = resolve_gqa_dir()
    if split == "submission":
        if balanced:
            raise ValueError(
                "The submission split has no balanced file. "
                "Use balanced=False."
            )
        return [gqa_dir / "submission_all_questions.json"]
    if balanced:
        return [gqa_dir / f"{split}_balanced_questions.json"]
    if split == "train":
        shard_dir = gqa_dir / "train_all_questions"
        return [
            shard_dir / f"train_all_questions_{i}.json"
            for i in range(GQA_TRAIN_ALL_SHARDS)
        ]
    return [gqa_dir / f"{split}_all_questions.json"]


def resolve_gqa_images_dir() -> Path:
    """Resolve the path to the GQA images directory.

    Returns:
        Path: The path to `data/gqa/images`.
    """
    return resolve_gqa_dir() / "images"


def resolve_gqa_image_file(image_id: str) -> Path:
    """Resolve the path to one GQA image.

    Args:
        image_id (str): The image ID, as in the `imageId` field of the
            question files.

    Returns:
        Path: The path to `images/<image_id>.jpg`.
    """
    return resolve_gqa_images_dir() / f"{image_id}.jpg"


def resolve_results_dir(
    experiment: str, subdirs: list[str] | None = None
) -> Path:
    """Resolve the path to the results directory for the given experiment.
    Optionally, specify any subdirectories in the experiment's results
    directory to resolve the path to.

    Args:
        experiment (str): The name of the experiment to resolve the path to the
            results directory for.
        subdirs (list[str] | None): The subdirectories to resolve the path to
            in the experiment's results directory. Defaults to None.

    Returns:
        Path: The path to the results directory for the given experiment and
            subdirectories, if specified. If no subdirectories are specified,
            return the path to the experiment's results directory.
    """
    path = resolve_root_dir() / "experiments" / experiment / "results"
    if subdirs is not None:
        for subdir in subdirs:
            path /= subdir
    path.mkdir(parents=True, exist_ok=True)
    return path
