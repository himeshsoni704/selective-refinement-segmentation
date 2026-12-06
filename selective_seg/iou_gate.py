"""Pooled count metrics. Arrays use image, tile, action, truth, prediction."""

import numpy as np


def counts(y, pred, c):
    y, pred = np.asarray(y), np.asarray(pred)
    valid = (y >= 0) & (y < c)
    return np.bincount(
        c * y[valid].astype(np.int64) + pred[valid], minlength=c * c
    ).reshape(c, c)


def parts(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    return tp, cm.sum(-1) + cm.sum(-2) - tp


def score(cm):
    tp, union = parts(cm)
    if tp.shape[-1] == 2:
        return tp[..., 1] / np.maximum(1, union[..., 1])
    return (tp / np.maximum(1, union)).sum(-1) / np.maximum(1, (union > 0).sum(-1))


def choose(values, k, shared=False, cap=False):
    """Exactly k calls per image or the same total pooled across images."""
    n, t, _ = values.shape
    if not 0 <= k <= t:
        raise ValueError("invalid tile count")
    best = values.argmax(-1)
    utility = values.max(-1)
    rows = utility.reshape(1, -1) if shared else utility
    order = np.argsort(-rows, axis=1, kind="stable")
    take = np.zeros_like(rows, bool)
    np.put_along_axis(take, order[:, : k * n if shared else k], True, axis=1)
    mask = take.reshape(n, t)
    if cap:
        mask &= utility > 0
    return np.where(mask, best + 1, 0)


def total(cm, actions):
    i, j = np.indices(actions.shape)
    return cm[i, j, actions].sum((0, 1))


def oracle(cm, k, shared):
    """Exact binary fractional optimization, greedy multiclass marginal mIoU."""
    n, t, _, c, _ = cm.shape
    base = cm[:, :, 0].sum((0, 1))
    delta = cm[:, :, 1:] - cm[:, :, :1]
    if c == 2:
        tp, u = parts(delta)
        ratio = score(base)
        for _ in range(100):
            action = choose(tp[..., 1] - ratio * u[..., 1], k, shared)
            new = score(total(cm, action))
            if abs(new - ratio) < 1e-13:
                return action
            ratio = new
        raise RuntimeError("fractional optimization did not converge")
    action = np.zeros((n, t), int)
    current = base.copy()
    for _ in range(n * k):
        gain = score(current + delta)
        gain[action > 0] = -np.inf
        if not shared:
            gain[(action > 0).sum(1) >= k] = -np.inf
        i, j, a = np.unravel_index(gain.argmax(), gain.shape)
        action[i, j] = a + 1
        current += delta[i, j, a]
    return action


def fit_gate(x, cm, seed):
    """Fit two marginal IoU heads. The keep action has fixed utility zero."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPRegressor

    base = cm[:, :, 0].sum((0, 1))
    target = (score(base + cm[:, :, 1:3] - cm[:, :, :1]) - score(base)) * np.prod(
        x.shape[:2]
    )
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(64, 32),
            random_state=seed,
            max_iter=400,
            alpha=0.01,
            tol=1e-7,
        ),
    ).fit(x.reshape(-1, x.shape[-1]), target.reshape(-1, 2))


def evaluate(x, cm, gate, k, seed):
    n, t = x.shape[:2]
    pred = gate.predict(x.reshape(n * t, -1)).reshape(n, t, 2)
    report = {}

    def add(name, a):
        mat = total(cm, a)
        report[name] = dict(
            iou=float(score(mat)),
            counts=mat.tolist(),
            calls=int((a > 0).sum()),
            actions=np.bincount(a.ravel(), minlength=cm.shape[2]).tolist(),
        )

    for a, name in enumerate(["coarse", "free", "context", "uniform", "shuffled"]):
        add(name, np.full((n, t), a))
    rng = np.random.default_rng(seed)
    signals = dict(
        random=rng.random((n, t)),
        entropy=x[:, :, 0],
        margin=x[:, :, 1],
        edge=x[:, :, 2],
        laplacian=x[:, :, 3],
    )
    for shared in (False, True):
        prefix = "offline_shared/" if shared else "fixed/"
        for a, name in [(1, "free"), (2, "context")]:
            pair = cm[:, :, [0, a]]
            for label, v in signals.items():
                add(prefix + name + "/" + label, choose(v[..., None], k, shared) * a)
            delta = pair[:, :, 1] - pair[:, :, 0]
            add(
                prefix + name + "/pixel_oracle",
                choose(np.trace(delta, axis1=-2, axis2=-1)[..., None], k, shared) * a,
            )
            add(prefix + name + "/iou_oracle", oracle(pair, k, shared) * a)
        add(prefix + "gate", choose(pred, k, shared))
        add(prefix + "gate_cap", choose(pred, k, shared, True))
        add(prefix + "joint_iou_oracle", oracle(cm[:, :, :3], k, shared))
        add(
            prefix + "entropy_gate",
            choose(signals["entropy"][..., None], k, shared) * (1 + pred.argmax(-1)),
        )
    return report
