"""Live label validation must not spend judge calls on impossible runs."""

from collections.abc import Callable
from pathlib import Path

import pytest

from judge_checker import CallableJudge, InputError, Item, JudgeCard, estimate, probe


@pytest.fixture
def test_items(tmp_path: Path) -> Path:
    path = tmp_path / "test.csv"
    path.write_text(
        "id,output\n" + "".join(f"t{i},test response number {i}\n" for i in range(20)),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("run", [estimate, probe])
@pytest.mark.parametrize("annotator", [None, "b"])
def test_all_missing_selected_labels_before_any_call(
    run: Callable[..., JudgeCard], tmp_path: Path, annotator: str | None
) -> None:
    path = tmp_path / "labels.csv"
    if annotator is None:
        content = "id,output,human_label\n" + "".join(
            f"i{i},response number {i},\n" for i in range(20)
        )
    else:
        content = "id,output,human_label_a,human_label_b\n" + "".join(
            f"i{i},response number {i},{i % 2},\n" for i in range(20)
        )
    path.write_text(content, encoding="utf-8")
    calls: list[str] = []

    def score(item: Item) -> int:
        calls.append(item.id)
        return 1

    with pytest.raises(
        InputError, match="all human labels are missing; there is nothing to compare the judge with"
    ):
        run(path, CallableJudge(score, id="counting"), annotator=annotator, cache=None)
    assert calls == []


@pytest.mark.parametrize("selection", ["single", "selected", "consensus"])
@pytest.mark.parametrize(("label", "missing_class"), [(0, "pass"), (1, "fail")])
def test_one_class_calibration_before_any_call(
    tmp_path: Path, test_items: Path, label: int, missing_class: str, selection: str
) -> None:
    path = tmp_path / "labels.csv"
    annotator = None
    if selection == "single":
        content = "id,output,human_label\n" + "".join(
            f"i{i},response number {i},{label}\n" for i in range(20)
        )
    elif selection == "selected":
        annotator = "b"
        content = "id,output,human_label_a,human_label_b\n" + "".join(
            f"i{i},response number {i},{i % 2},{label}\n" for i in range(20)
        )
    else:
        content = "id,output,human_label_a,human_label_b,human_label_c\n" + "".join(
            f"i{i},response number {i},{label},{label},{i % 2}\n" for i in range(20)
        )
    path.write_text(content, encoding="utf-8")
    calls: list[str] = []

    def score(item: Item) -> int:
        calls.append(item.id)
        return int(item.id[1:]) % 2

    with pytest.raises(InputError, match=f"the calibration set has no human-{missing_class} items"):
        estimate(
            path, CallableJudge(score, id="counting"), test_items, annotator=annotator, cache=None
        )
    assert calls == []


@pytest.mark.parametrize("run", [estimate, probe])
@pytest.mark.parametrize("label", [0, 1])
def test_one_class_labels_work_without_correction(
    run: Callable[..., JudgeCard], tmp_path: Path, label: int
) -> None:
    path = tmp_path / "labels.csv"
    path.write_text(
        "id,output,human_label\n"
        + "".join(f"i{i},response number {i},{label}\n" for i in range(20)),
        encoding="utf-8",
    )
    calls: list[str] = []

    def score(item: Item) -> int:
        calls.append(item.id)
        return label

    card = run(path, CallableJudge(score, id="counting"), cache=None)
    assert card.agreement.percent_agreement.value == 1.0
    assert card.corrected_pass_rate is None
    assert set(calls) == {f"i{i}" for i in range(20)}


@pytest.mark.parametrize("selection", ["single", "selected", "consensus"])
def test_two_class_calibration_with_missing_labels_still_works(
    tmp_path: Path, test_items: Path, selection: str
) -> None:
    path = tmp_path / "labels.csv"
    annotator = None
    if selection == "single":
        content = "id,output,human_label\n" + "".join(
            f"i{i},response number {i},{i % 2 if i < 18 else ''}\n" for i in range(20)
        )
    elif selection == "selected":
        annotator = "b"
        content = "id,output,human_label_a,human_label_b\n" + "".join(
            f"i{i},response number {i},,{i % 2 if i < 18 else ''}\n" for i in range(20)
        )
    else:
        content = "id,output,human_label_a,human_label_b\n" + "".join(
            f"i{i},response number {i},{i % 2 if i < 18 else ''},{i % 2 if i < 18 else ''}\n"
            for i in range(20)
        )
    path.write_text(content, encoding="utf-8")
    calls: list[str] = []

    def score(item: Item) -> int:
        calls.append(item.id)
        return int(item.id[1:]) % 2

    card = estimate(
        path, CallableJudge(score, id="counting"), test_items, annotator=annotator, cache=None
    )
    assert card.agreement.percent_agreement.value == 1.0
    assert card.corrected_pass_rate is not None
    assert len(calls) == 40
