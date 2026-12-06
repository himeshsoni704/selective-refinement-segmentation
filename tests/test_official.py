import numpy as np
from PIL import Image
from selective_seg.official import metrics, paired, stage, EXPORT


def test_unknown_penalty():
    m = np.zeros((7, 7), int)
    m[1, 1] = m[1, 0] = 10
    assert metrics(m) == 0.5
    assert metrics(np.eye(7)) == 1


def test_paired():
    a = np.array([np.eye(2, dtype=int)] * 4)
    assert paired(a, a, 42)["paired_image_ci95"] == [0, 0]


def test_indexed(tmp_path, monkeypatch):
    import selective_seg.official as o

    monkeypatch.setattr(o, "read_sample", lambda *args: (None, np.array([[0, 5, 255]])))
    image = tmp_path / "a.jpg"
    image.touch()
    rows = [
        dict(split=r, image=str(image)) for r in ("train", "selector", "val", "test")
    ]
    stage(dict(config=dict(classes=6), records=rows), tmp_path)
    assert (tmp_path / "test.txt").read_text() == "im00003\n"
    assert np.array(Image.open(tmp_path / "test/im00003_mask.png")).tolist() == [
        [1, 6, 0]
    ]
    assert not (tmp_path / "selector").exists()


def test_export(tmp_path, monkeypatch):
    import pickle

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/test.txt").write_text("first\nsecond\n")
    a = np.eye(3, dtype=np.uint8)
    np.save("tmp.npy", a)
    (tmp_path / "pred.pkl").write_bytes(pickle.dumps(["tmp.npy", 1 - a]))
    exec(EXPORT, {})
    assert np.array_equal(np.load("first.npy"), a)
    assert np.array_equal(np.load("second.npy"), 1 - a)
