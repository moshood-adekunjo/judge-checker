"""Live runs must reject unusable labels before spending any judge calls."""

from collections.abc import Callable
from pathlib import Path

import pytest

from judge_checker import CallableJudge, InputError, Item, JudgeCard, estimate, probe


@pytest.fixture
def labels(tmp_path: Path) -> Path:
    path = tmp_path / "labels.csv"
    path.write_text(
        "id,output,human_label_a,human_label_b\n"
        + "".join(f"i{i},response number {i},{i % 2},{1 - i % 2}\n" for i in range(20))
    )
    return path


@pytest.mark.parametrize("run", [estimate, probe])
@pytest.mark.parametrize(
    ("minimum", "reason"),
    [(1, "20 tied or disagreeing"), (3, "20 with fewer than 3 labels")],
)
def test_no_consensus_before_any_call(
    run: Callable[..., JudgeCard], labels: Path, minimum: int, reason: str
) -> None:
    calls = 0

    def score(item: Item) -> int:
        nonlocal calls
        calls += 1
        return 1

    with pytest.raises(InputError, match=f"no item has a consensus label.*{reason}"):
        run(labels, CallableJudge(score, id="counting"), min_labels=minimum, cache=None)
    assert calls == 0


@pytest.mark.parametrize("run", [estimate, probe])
def test_selected_annotator_does_not_need_consensus(
    run: Callable[..., JudgeCard], labels: Path
) -> None:
    judge = CallableJudge(lambda item: int(item.id[1:]) % 2, id="parity")
    card = run(labels, judge, annotator="a", min_labels=3, cache=None)
    assert card.annotator == "a"
