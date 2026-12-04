"""Verification metrics. All functions take cosine DISTANCE (1 - cos sim): smaller = more similar."""
import numpy as np


def _acc(dist, same, thr):
    pred = dist < thr
    return float((pred == same).mean())


def best_threshold(dist, same, grid=None):
    grid = np.arange(0.0, 2.0, 0.0025) if grid is None else grid
    accs = [_acc(dist, same, t) for t in grid]
    i = int(np.argmax(accs))
    return float(grid[i]), float(accs[i])


def kfold_accuracy(dist, same, nfold=10):
    """LFW protocol: pick the threshold on 9 folds, measure on the 10th."""
    n = len(dist)
    folds = np.array_split(np.arange(n), nfold)
    accs = []
    for k in range(nfold):
        test = folds[k]
        train = np.concatenate([folds[j] for j in range(nfold) if j != k])
        thr, _ = best_threshold(dist[train], same[train])
        accs.append(_acc(dist[test], same[test], thr))
    thr_all, _ = best_threshold(dist, same)
    return float(np.mean(accs)), float(np.std(accs)), thr_all


def threshold_at_fmr(dist, same, target_fmr):
    """Largest threshold whose false-match rate on impostor pairs is <= target."""
    imp = np.sort(dist[~same])
    if len(imp) == 0:
        return None
    k = int(np.floor(target_fmr * len(imp)))
    # pairs with dist < thr are accepted; allow k impostors through
    thr = imp[k] if k < len(imp) else imp[-1] + 1e-6
    return float(thr)


def tar_at_fmr(dist, same, target_fmr):
    thr = threshold_at_fmr(dist, same, target_fmr)
    if thr is None or (~same).sum() == 0 or same.sum() == 0:
        return None, thr
    return float((dist[same] < thr).mean()), thr
