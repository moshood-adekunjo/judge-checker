"""No-consensus diagnostics explain why the labels file is unusable."""

from pathlib import Path
from typing import Literal

import pytest

from judge_checker import CallableJudge, InputError, Item, compare_judges, estimate, probe, validate


@pytest.mark.parametrize("entry_point", ["validate", "estimate", "probe", "compare"])
@pytest.mark.parametrize(
    ("first_labels", "combine", "minimum", "counts", "advice"),
    [
        (
            ",",
            "majority",
            1,
            (0, 0, 2),
            "the file has no human labels; fill in the label columns",
        ),
        (
            ",",
            "unanimous",
            1,
            (0, 0, 2),
            "the file has no human labels; fill in the label columns",
        ),
        (
            ",",
            "majority",
            3,
            (0, 0, 2),
            "the file has no human labels; fill in the label columns",
        ),
        (
            ",",
            "unanimous",
            3,
            (0, 0, 2),
            "the file has no human labels; fill in the label columns",
        ),
        (
            "1,0",
            "majority",
            1,
            (1, 0, 1),
            "the annotators disagree on every labelled item, so check the labels",
        ),
        (
            "1,0",
            "unanimous",
            1,
            (1, 0, 1),
            "use the majority rule instead of unanimous (--combine majority)",
        ),
        (
            "1,",
            "majority",
            2,
            (0, 1, 1),
            "lower the minimum number of labels (--min-labels)",
        ),
    ],
)
def test_no_consensus_advice(
    tmp_path: Path,
    entry_point: str,
    first_labels: str,
    combine: Literal["majority", "unanimous"],
    minimum: int,
    counts: tuple[int, int, int],
    advice: str,
) -> None:
    labels = tmp_path / "labels.csv"
    verdicts = tmp_path / "verdicts.csv"
    labels.write_text(
        f"id,output,human_label_a,human_label_b\n1,first answer,{first_labels}\n2,second answer,,\n"
    )
    verdicts.write_text("id,judge_label\n1,pass\n2,fail\n")

    calls = 0

    def score(item: Item) -> int:
        nonlocal calls
        calls += 1
        return 1

    with pytest.raises(InputError) as error:
        if entry_point == "validate":
            validate(labels, verdicts, combine=combine, min_labels=minimum)
        elif entry_point == "compare":
            compare_judges(labels, verdicts, verdicts, combine=combine, min_labels=minimum)
        else:
            run = estimate if entry_point == "estimate" else probe
            run(
                labels,
                CallableJudge(score, id="counting"),
                combine=combine,
                min_labels=minimum,
                cache=None,
            )
    assert calls == 0
    tied, below_min, unlabelled = counts
    assert str(error.value) == (
        f"no item has a consensus label ({tied} tied or disagreeing, "
        f"{below_min} with fewer than {minimum} labels, {unlabelled} unlabelled); {advice}"
    )
