"""Pure-NumPy binary classification metrics for imbalanced wildfire ignition tasks.

Uses ZERO scikit-learn imports so evaluation utilities remain runnable even in
restricted environments where compiled sklearn extensions are unavailable.

IMPORTANT:
These are evaluation functions only. Calling them on dummy test vectors does
NOT represent a trained wildfire prediction model or real-world accuracy.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _validate_binary_targets(y_true: np.ndarray) -> np.ndarray:
    arr = np.asarray(y_true)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("y_true must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y_true contains NaN or infinite values")
    unique = set(np.unique(arr).tolist())
    if not unique.issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"y_true must contain only binary values {{0, 1}}, got {sorted(unique)}")
    return arr.astype(np.int8)


def _validate_probabilities(y_prob: np.ndarray, expected_len: int) -> np.ndarray:
    arr = np.asarray(y_prob, dtype=np.float64)
    if arr.ndim != 1 or arr.size != expected_len:
        raise ValueError(f"y_prob must be a 1D array of length {expected_len}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y_prob contains NaN or infinite values")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("y_prob values must be within [0, 1]")
    return arr


def confusion_matrix_binary(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, Any]:
    """Compute binary confusion matrix counts [[TN, FP], [FN, TP]]."""
    yt = _validate_binary_targets(y_true)
    yp = _validate_binary_targets(y_pred)
    if yp.size != yt.size:
        raise ValueError("y_true and y_pred must have the same length")

    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "labels": [0, 1],
        "matrix": [[tn, fp], [fn, tp]],
    }


def precision_recall_f1(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute accuracy, precision, recall, F1, specificity, and balanced accuracy."""
    cm = confusion_matrix_binary(y_true, y_pred)
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    total = tn + fp + fn + tp

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    return {
        "accuracy": round(accuracy, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
    }


def average_precision_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    """Compute step-function Average Precision (PR-AUC), matching sklearn semantics.

    Returns None when y_true has no positive examples (PR-AUC undefined).
    Properly handles tied probability scores by evaluating cumulative TP/FP
    only at the final index of each distinct score threshold.
    """
    yt = _validate_binary_targets(y_true)
    yp = _validate_probabilities(y_prob, yt.size)

    total_pos = int(np.sum(yt == 1))
    if total_pos == 0:
        return None

    # Sort descending by predicted score
    order = np.argsort(-yp, kind="mergesort")
    y_sorted = yt[order]
    p_sorted = yp[order]

    # Distinct score group endpoints (handles ties accurately)
    distinct_idx = np.where(np.diff(p_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted == 1)[threshold_idx].astype(np.float64)
    fps = np.cumsum(y_sorted == 0)[threshold_idx].astype(np.float64)

    precisions = tps / (tps + fps)
    recalls = tps / float(total_pos)

    # Prepend recall=0.0 baseline for rectangular integration: sum((r_i - r_{i-1}) * p_i)
    prev_recalls = np.r_[0.0, recalls[:-1]]
    ap = float(np.sum((recalls - prev_recalls) * precisions))
    return round(ap, 6)


def roc_auc_binary(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    """Compute exact Mann-Whitney U ROC-AUC with average-rank tie handling.

    Returns None when only one class is present in y_true.
    """
    yt = _validate_binary_targets(y_true)
    yp = _validate_probabilities(y_prob, yt.size)

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(yp, kind="mergesort")
    p_sorted = yp[order]
    y_sorted = yt[order]

    # Compute 1-based average ranks for tied scores
    ranks = np.empty(p_sorted.size, dtype=np.float64)
    i = 0
    n = p_sorted.size
    while i < n:
        j = i
        while j + 1 < n and p_sorted[j + 1] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1

    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (float(n_pos) * float(n_neg))
    return round(float(auc), 6)


def brier_score_binary(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (mean squared error of predicted probabilities)."""
    yt = _validate_binary_targets(y_true).astype(np.float64)
    yp = _validate_probabilities(y_prob, yt.size)
    return round(float(np.mean((yp - yt) ** 2)), 6)


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    sweep_thresholds: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> Dict[str, Any]:
    """Comprehensive imbalance-aware binary evaluation report (zero sklearn imports)."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be within [0, 1], got {threshold}")

    yt = _validate_binary_targets(y_true)
    yp = _validate_probabilities(y_prob, yt.size)
    y_pred = (yp >= threshold).astype(np.int8)

    n_total = int(yt.size)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    prevalence = float(n_pos / n_total)
    imbalance_ratio = round(float(n_neg / n_pos), 4) if n_pos > 0 else None

    cm = confusion_matrix_binary(yt, y_pred)
    scores = precision_recall_f1(yt, y_pred)
    pr_auc = average_precision_pr_auc(yt, yp)
    roc_auc = roc_auc_binary(yt, yp)
    brier = brier_score_binary(yt, yp)

    # Always-negative (majority-class when imbalanced) baseline
    dummy_zero = np.zeros_like(yt)
    baseline_zero_scores = precision_recall_f1(yt, dummy_zero)

    # Threshold sweep to support recall/precision tradeoff under class imbalance
    sweep: List[Dict[str, Any]] = []
    best_entry: Optional[Dict[str, Any]] = None
    for thr in sweep_thresholds:
        preds_t = (yp >= float(thr)).astype(np.int8)
        m_t = precision_recall_f1(yt, preds_t)
        entry = {
            "threshold": round(float(thr), 3),
            "precision": m_t["precision"],
            "recall": m_t["recall"],
            "f1": m_t["f1"],
            "balanced_accuracy": m_t["balanced_accuracy"],
        }
        sweep.append(entry)
        if best_entry is None or entry["f1"] > best_entry["f1"]:
            best_entry = entry

    return {
        "threshold": round(float(threshold), 3),
        "class_balance": {
            "total": n_total,
            "positive_count": n_pos,
            "negative_count": n_neg,
            "positive_rate_prevalence": round(prevalence, 4),
            "negative_to_positive_ratio": imbalance_ratio,
        },
        "metrics": {
            **scores,
            "pr_auc_average_precision": pr_auc,
            "roc_auc": roc_auc,
            "brier_score": brier,
        },
        "confusion_matrix": cm,
        "baselines": {
            "always_negative": {
                **baseline_zero_scores,
                "pr_auc_no_skill_prevalence": round(prevalence, 4),
                "roc_auc_random_chance": 0.5,
            }
        },
        "threshold_sweep": sweep,
        "best_f1_threshold_in_sweep": best_entry,
    }


def _run_self_test() -> Dict[str, Any]:
    """Deterministic unit checks on synthetic toy arrays (NOT a trained model result)."""
    # Test 1: Perfect ranking with class imbalance (20% positive)
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    y_prob = np.array([0.9, 0.2, 0.8, 0.1, 0.05, 0.3, 0.4, 0.15, 0.1, 0.02])
    rep = evaluate_binary_predictions(y_true, y_prob, threshold=0.5)
    assert rep["confusion_matrix"]["matrix"] == [[8, 0], [0, 2]]
    assert rep["metrics"]["precision"] == 1.0
    assert rep["metrics"]["recall"] == 1.0
    assert rep["metrics"]["f1"] == 1.0
    assert rep["metrics"]["pr_auc_average_precision"] == 1.0
    assert rep["metrics"]["roc_auc"] == 1.0

    # Test 2: Tied scores (constant prediction = 0.5) -> ROC-AUC == 0.5, AP == prevalence
    y_tied = np.array([1, 0, 0, 0, 1], dtype=np.int8)
    p_tied = np.full(5, 0.5)
    assert roc_auc_binary(y_tied, p_tied) == 0.5
    assert average_precision_pr_auc(y_tied, p_tied) == 0.4

    # Test 3: Mixed realistic imbalanced example (hand-verified AP)
    y_mix = np.array([1, 0, 1, 0], dtype=np.int8)
    p_mix = np.array([0.9, 0.7, 0.4, 0.2])
    # Ranked: (1,0.9)->P=1,R=0.5; (0,0.7)->P=0.5,R=0.5; (1,0.4)->P=2/3,R=1.0; (0,0.2)->P=0.5,R=1.0
    # AP = 0.5 * 1.0 + 0.5 * (2/3) = 0.833333
    ap_mix = average_precision_pr_auc(y_mix, p_mix)
    assert ap_mix is not None and abs(ap_mix - (5.0 / 6.0)) < 1e-5
    rep_mix = evaluate_binary_predictions(y_mix, p_mix, threshold=0.5)
    assert rep_mix["confusion_matrix"]["matrix"] == [[1, 1], [1, 1]]
    assert rep_mix["metrics"]["precision"] == 0.5
    assert rep_mix["metrics"]["recall"] == 0.5
    assert rep_mix["metrics"]["f1"] == 0.5

    # Test 4: Single-class guard
    assert average_precision_pr_auc(np.zeros(4), np.full(4, 0.2)) is None
    assert roc_auc_binary(np.zeros(4), np.full(4, 0.2)) is None

    return {
        "self_test": "PASSED",
        "note": "Toy deterministic metric verification only (not trained model results).",
        "perfect_case_pr_auc": rep["metrics"]["pr_auc_average_precision"],
        "tied_case_roc_auc": roc_auc_binary(y_tied, p_tied),
        "tied_case_pr_auc": average_precision_pr_auc(y_tied, p_tied),
        "mixed_case_pr_auc": ap_mix,
    }


if __name__ == "__main__":
    print(json.dumps(_run_self_test(), indent=2))
