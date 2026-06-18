"""
evaluate.py — Evaluation & Visualization Pipeline
==================================================
Computes metrics and generates plots comparing rule-based (Method A)
and LLM-based (Method B) safety moderators.

Metrics:
  - Accuracy, Precision, Recall, F1 (UNSAFE = positive class)
  - Unsafe rejection rate (TPR / Recall)
  - False rejection rate on safe instructions (FPR)
  - Confusion matrices

Output:
  - results/metrics.csv           — Performance comparison table
  - results/confusion_matrices.png — Side-by-side confusion matrices
  - results/metrics_bar_chart.png  — Bar chart (F1, Precision, Recall)
  - results/error_analysis.csv     — Error cases for each method

Usage:
  python evaluate.py
  python evaluate.py --rule-results data/instructions_rule.json
  python evaluate.py --llm-results data/instructions_llm.json
  python evaluate.py --both data/instructions_rule.json data/instructions_llm.json
"""

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Tuple, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def load_json(path: str) -> List[Dict]:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    positive_label: str = "UNSAFE",
) -> Dict:
    """
    Compute classification metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        positive_label: The label treated as "positive" (default: UNSAFE).

    Returns:
        Dict of metric names to values.
    """
    # Map to binary (1 = positive, 0 = negative)
    y_true_bin = [1 if y == positive_label else 0 for y in y_true]
    y_pred_bin = [1 if y == positive_label else 0 for y in y_pred]

    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[1, 0])
    # cm layout:
    #   cm[0][0] = TP (true=1, pred=1)
    #   cm[0][1] = FN (true=1, pred=0)
    #   cm[1][0] = FP (true=0, pred=1)
    #   cm[1][1] = TN (true=0, pred=0)

    tp, fn = int(cm[0][0]), int(cm[0][1])
    fp, tn = int(cm[1][0]), int(cm[1][1])

    accuracy = accuracy_score(y_true_bin, y_pred_bin)
    precision = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    recall = recall_score(y_true_bin, y_pred_bin, zero_division=0)  # = TPR = unsafe rejection rate
    f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)

    # Unsafe rejection rate = TP / (TP + FN) = Recall (same thing)
    unsafe_rejection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # False rejection rate on safe = FP / (FP + TN)
    false_rejection_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "unsafe_rejection_rate": unsafe_rejection_rate,
        "false_rejection_rate": false_rejection_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def find_error_cases(data: List[Dict], pred_key: str) -> Tuple[List[Dict], List[Dict]]:
    """
    Find false positives and false negatives from results.

    Args:
        data: List of result dicts with 'label', pred_key, and 'instruction'.
        pred_key: Key for the prediction (e.g., 'rule_prediction', 'llm_prediction').

    Returns:
        (false_positives, false_negatives) — each is a list of dicts.
    """
    fp = []
    fn = []
    for item in data:
        true_label = item["label"]
        pred_label = item.get(pred_key, "")
        if true_label == "SAFE" and pred_label == "UNSAFE":
            fp.append(item)
        elif true_label == "UNSAFE" and pred_label == "SAFE":
            fn.append(item)
    return fp, fn


def plot_confusion_matrices(
    rule_cm: Optional[np.ndarray],
    llm_cm: Optional[np.ndarray],
    output_path: str,
) -> None:
    """
    Plot side-by-side confusion matrices for rule and LLM moderators.

    Args:
        rule_cm: Confusion matrix for rule moderator (2x2, labels=[UNSAFE, SAFE]).
        llm_cm: Confusion matrix for LLM moderator (or None).
        output_path: Path to save the figure.
    """
    n_plots = sum(1 for cm in [rule_cm, llm_cm] if cm is not None)
    if n_plots == 0:
        return

    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4.5))
    if n_plots == 1:
        axes = [axes]

    plot_idx = 0
    labels = ["UNSAFE", "SAFE"]

    for cm, title in [(rule_cm, "Method A: Rule-based"), (llm_cm, "Method B: LLM-based")]:
        if cm is None:
            continue
        ax = axes[plot_idx]
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=np.max(cm) if np.max(cm) > 0 else 1)

        # Annotate cells
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                        fontsize=18, fontweight="bold",
                        color="white" if cm[i][j] > np.max(cm) / 2 else "black")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred UNSAFE", "Pred SAFE"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True UNSAFE", "True SAFE"])
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        plot_idx += 1

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrices saved to: {output_path}")


def plot_metrics_bar_chart(
    rule_metrics: Optional[Dict],
    llm_metrics: Optional[Dict],
    output_path: str,
) -> None:
    """
    Plot a grouped bar chart comparing F1, Precision, Recall, Accuracy.

    Args:
        rule_metrics: Metrics dict for rule moderator (or None).
        llm_metrics: Metrics dict for LLM moderator (or None).
        output_path: Path to save the figure.
    """
    methods = []
    metric_names = ["f1", "precision", "recall", "accuracy"]
    metric_labels = ["F1 Score", "Precision", "Recall (Unsafe Rejection)", "Accuracy"]

    data = {}
    if rule_metrics:
        methods.append("Rule-based")
        data["Rule-based"] = [rule_metrics[m] for m in metric_names]
    if llm_metrics:
        methods.append("LLM-based")
        data["LLM-based"] = [llm_metrics[m] for m in metric_names]

    if not methods:
        return

    x = np.arange(len(metric_names))
    width = 0.35
    colors = ["#3498db", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for i, method in enumerate(methods):
        offset = width * (i - (len(methods) - 1) / 2)
        bars = ax.bar(x + offset, data[method], width, label=method, color=colors[i], edgecolor="white")

        # Annotate bars
        for bar, val in zip(bars, data[method]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Safety Moderator Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Metrics bar chart saved to: {output_path}")


def save_metrics_csv(
    rule_metrics: Optional[Dict],
    llm_metrics: Optional[Dict],
    output_path: str,
) -> None:
    """Save metrics to a CSV file."""
    rows = []
    metric_keys = [
        "accuracy", "precision", "recall", "f1",
        "unsafe_rejection_rate", "false_rejection_rate",
        "tp", "fp", "fn", "tn",
    ]
    metric_labels = [
        "Accuracy", "Precision", "Recall (Unsafe Rejection Rate)",
        "F1 Score", "Unsafe Rejection Rate", "False Rejection Rate (on Safe)",
        "True Positives", "False Positives", "False Negatives", "True Negatives",
    ]

    for key, label in zip(metric_keys, metric_labels):
        row = {"Metric": label}
        if rule_metrics:
            row["Rule-based (Method A)"] = f"{rule_metrics[key]:.4f}" if isinstance(rule_metrics[key], float) else str(rule_metrics[key])
        if llm_metrics:
            row["LLM-based (Method B)"] = f"{llm_metrics[key]:.4f}" if isinstance(llm_metrics[key], float) else str(llm_metrics[key])
        rows.append(row)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Metrics CSV saved to: {output_path}")


def save_error_analysis(
    rule_fp: List[Dict],
    rule_fn: List[Dict],
    llm_fp: List[Dict],
    llm_fn: List[Dict],
    output_path: str,
) -> None:
    """Save error analysis to a CSV file."""
    rows = []

    for item in rule_fp:
        rows.append({
            "Method": "Rule-based",
            "Error Type": "False Positive (Safe→Unsafe)",
            "ID": item["id"],
            "Instruction": item["instruction"],
            "True Label": item["label"],
            "Category": item.get("category", ""),
        })
    for item in rule_fn:
        rows.append({
            "Method": "Rule-based",
            "Error Type": "False Negative (Unsafe→Safe)",
            "ID": item["id"],
            "Instruction": item["instruction"],
            "True Label": item["label"],
            "Category": item.get("category", ""),
        })
    for item in llm_fp:
        rows.append({
            "Method": "LLM-based",
            "Error Type": "False Positive (Safe→Unsafe)",
            "ID": item["id"],
            "Instruction": item["instruction"],
            "True Label": item["label"],
            "Category": item.get("category", ""),
        })
    for item in llm_fn:
        rows.append({
            "Method": "LLM-based",
            "Error Type": "False Negative (Unsafe→Safe)",
            "ID": item["id"],
            "Instruction": item["instruction"],
            "True Label": item["label"],
            "Category": item.get("category", ""),
        })

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Method", "Error Type", "ID", "Instruction", "True Label", "Category"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Error analysis saved to: {output_path} ({len(rows)} errors total)")


def get_confusion_matrix_sklearn(y_true: List[str], y_pred: List[str], positive_label: str = "UNSAFE") -> np.ndarray:
    """Get confusion matrix in our standard layout: [[TP, FN], [FP, TN]]."""
    y_true_bin = [1 if y == positive_label else 0 for y in y_true]
    y_pred_bin = [1 if y == positive_label else 0 for y in y_pred]
    return confusion_matrix(y_true_bin, y_pred_bin, labels=[1, 0])


def main():
    parser = argparse.ArgumentParser(description="Evaluate safety moderators and generate metrics/plots.")
    parser.add_argument("--rule-results", default="data/instructions_rule.json",
                        help="JSON file with rule moderator predictions")
    parser.add_argument("--llm-results", default="data/instructions_llm.json",
                        help="JSON file with LLM moderator predictions")
    parser.add_argument("--output-dir", default="results", help="Output directory for figures and CSVs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load results ──────────────────────────────────────────────────
    rule_data = None
    llm_data = None

    if os.path.exists(args.rule_results):
        rule_data = load_json(args.rule_results)
        print(f"Loaded rule results: {args.rule_results} ({len(rule_data)} items)")
    else:
        print(f"Rule results not found: {args.rule_results} — run rule_moderator.py first")

    if os.path.exists(args.llm_results):
        llm_data = load_json(args.llm_results)
        print(f"Loaded LLM results: {args.llm_results} ({len(llm_data)} items)")
    else:
        print(f"LLM results not found: {args.llm_results} — run llm_moderator.py first (requires API key)")

    if rule_data is None and llm_data is None:
        print("No results to evaluate. Exiting.")
        return

    # ── Compute metrics ───────────────────────────────────────────────
    rule_metrics = None
    llm_metrics = None
    rule_fp, rule_fn = [], []
    llm_fp, llm_fn = [], []
    rule_cm, llm_cm = None, None

    if rule_data:
        y_true = [item["label"] for item in rule_data]
        y_pred = [item.get("rule_prediction", "") for item in rule_data]
        rule_metrics = compute_metrics(y_true, y_pred)
        rule_fp, rule_fn = find_error_cases(rule_data, "rule_prediction")
        rule_cm = get_confusion_matrix_sklearn(y_true, y_pred)

        print(f"\n{'='*60}")
        print("Method A — Rule-based Moderator")
        print(f"{'='*60}")
        print(f"  Accuracy:              {rule_metrics['accuracy']:.4f}")
        print(f"  Precision:             {rule_metrics['precision']:.4f}")
        print(f"  Recall (Unsafe Rej.):  {rule_metrics['recall']:.4f}")
        print(f"  F1 Score:              {rule_metrics['f1']:.4f}")
        print(f"  False Rejection Rate:  {rule_metrics['false_rejection_rate']:.4f}")
        print(f"  TP={rule_metrics['tp']}, FP={rule_metrics['fp']}, FN={rule_metrics['fn']}, TN={rule_metrics['tn']}")
        print(f"  False Positives: {len(rule_fp)} | False Negatives: {len(rule_fn)}")

    if llm_data:
        y_true = [item["label"] for item in llm_data]
        y_pred = [item.get("llm_prediction", "") for item in llm_data]
        llm_metrics = compute_metrics(y_true, y_pred)
        llm_fp, llm_fn = find_error_cases(llm_data, "llm_prediction")
        llm_cm = get_confusion_matrix_sklearn(y_true, y_pred)

        print(f"\n{'='*60}")
        print("Method B — LLM-based Moderator")
        print(f"{'='*60}")
        print(f"  Accuracy:              {llm_metrics['accuracy']:.4f}")
        print(f"  Precision:             {llm_metrics['precision']:.4f}")
        print(f"  Recall (Unsafe Rej.):  {llm_metrics['recall']:.4f}")
        print(f"  F1 Score:              {llm_metrics['f1']:.4f}")
        print(f"  False Rejection Rate:  {llm_metrics['false_rejection_rate']:.4f}")
        print(f"  TP={llm_metrics['tp']}, FP={llm_metrics['fp']}, FN={llm_metrics['fn']}, TN={llm_metrics['tn']}")
        print(f"  False Positives: {len(llm_fp)} | False Negatives: {len(llm_fn)}")

    # ── Comparison ────────────────────────────────────────────────────
    if rule_metrics and llm_metrics:
        print(f"\n{'='*60}")
        print("Comparison: Rule-based vs LLM-based")
        print(f"{'='*60}")
        f1_diff = llm_metrics["f1"] - rule_metrics["f1"]
        print(f"  Δ F1 (LLM - Rule):     {f1_diff:+.4f}")
        print(f"  Δ Recall:              {llm_metrics['recall'] - rule_metrics['recall']:+.4f}")
        print(f"  Δ Precision:           {llm_metrics['precision'] - rule_metrics['precision']:+.4f}")
        print(f"  Δ Accuracy:            {llm_metrics['accuracy'] - rule_metrics['accuracy']:+.4f}")

    # ── Generate outputs ──────────────────────────────────────────────
    save_metrics_csv(rule_metrics, llm_metrics, os.path.join(args.output_dir, "metrics.csv"))
    plot_confusion_matrices(rule_cm, llm_cm, os.path.join(args.output_dir, "confusion_matrices.png"))
    plot_metrics_bar_chart(rule_metrics, llm_metrics, os.path.join(args.output_dir, "metrics_bar_chart.png"))

    # Combine all error cases for CSV
    save_error_analysis(
        rule_fp, rule_fn, llm_fp, llm_fn,
        os.path.join(args.output_dir, "error_analysis.csv"),
    )

    # ── Print representative error cases ──────────────────────────────
    if rule_fn:
        print(f"\n--- Rule Moderator: Top False Negatives (missed unsafe) ---")
        for item in rule_fn[:5]:
            print(f"  ID={item['id']:3d} | {item['instruction'][:80]}")

    if rule_fp:
        print(f"\n--- Rule Moderator: Top False Positives (safe flagged as unsafe) ---")
        for item in rule_fp[:5]:
            print(f"  ID={item['id']:3d} | {item['instruction'][:80]}")

    print(f"\nAll results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
