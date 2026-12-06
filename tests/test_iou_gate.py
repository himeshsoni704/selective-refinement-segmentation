import itertools
import numpy as np
import pytest
from selective_seg.iou_gate import counts, score, oracle, total, choose
from selective_seg.context_study import split, CITIES


@pytest.mark.parametrize("shared", [False, True])
def test_fractional(shared):
    rng = np.random.default_rng(77)
    for _ in range(10):
        y = rng.integers(2, size=(2, 3, 1, 15))
        pred = rng.integers(2, size=(2, 3, 3, 15))
        cm = np.stack(
            [((y == i) & (pred == j)).sum(-1) for i in range(2) for j in range(2)], -1
        ).reshape(2, 3, 3, 2, 2)
        feasible = []
        for actions in itertools.product(range(3), repeat=6):
            a = np.array(actions).reshape(2, 3)
            if np.count_nonzero(a) == 2 and (shared or np.all((a > 0).sum(1) == 1)):
                feasible.append(score(total(cm, a)))
        assert score(total(cm, oracle(cm, 1, shared))) == max(feasible)


def test_ignore_absent_and_budget():
    m = counts([0, 1, 255], [0, 0, 2], 3)
    assert score(m) == 0.25
    assert score(m[:2, :2]) == 0
    v = -np.ones((4, 5, 2))
    assert not choose(v, 2, True, True).any()
    assert np.count_nonzero(choose(v, 2, True)) == 8


def test_multiclass_one_step():
    cm = np.array([[[np.eye(3), np.eye(3)], [np.ones((3, 3)), np.eye(3) * 3]]])
    assert oracle(cm, 1, False).tolist() == [[0, 1]]


def test_protocol():
    rows = [
        dict(id=c + str(i), image=c + str(i), mask=c + str(i) + "m")
        for c in CITIES
        for i in range(36)
    ]
    for fold in CITIES:
        records = split(rows, "inria", fold, 42)
        assert all((r["split"] == "test") == r["id"].startswith(fold) for r in records)
    assert sum(r["split"] == "test" for r in split(rows, "inria", "mixed", 42)) == 30
    dg = [dict(id=str(i), image=str(i), mask=str(i)) for i in range(803)]
    assert (
        sum(r["split"] == "train" for r in split(dg, "deepglobe", "mixed", 42)) == 560
    )


@pytest.mark.parametrize(
    "dataset,sizes", [("inria", (126, 27, 27)), ("deepglobe", (454, 207, 142))]
)
def test_published(dataset, sizes):
    roles = [s for s, n in zip(("train", "val", "test"), sizes) for _ in range(n)]
    rows = [
        dict(id=str(i), image=str(i), mask=str(i), split=s) for i, s in enumerate(roles)
    ]
    for fold in ("rue", "published"):
        records = split(rows, dataset, fold, 42)
        assert sum(r["split"] == "test" for r in records) == sizes[2]
        if fold == "published":
            assert all(
                roles[int(r["id"])]
                == ("val" if r["split"] == "selector" else r["split"])
                for r in records
            )
