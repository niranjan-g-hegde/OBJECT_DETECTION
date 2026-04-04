"""
core/analytics.py — Charts, Summaries & Time Utilities
======================================================
Post-session analytics: detection charts, session summaries, and
timestamp conversion for speed estimation.

Interview explanation:
  "Analytics are separated so they can run independently — the API
   server or Streamlit app can generate charts without importing
   the entire detection engine."
"""

import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def ts_to_seconds(timestamp: str) -> float:
    """Convert ISO timestamp string into Unix seconds for speed estimation math."""
    try:
        return datetime.fromisoformat(timestamp).timestamp()
    except (ValueError, TypeError):
        return time.time()


def save_chart(df: pd.DataFrame, path: str):
    """
    Save a 2-panel analytics chart to disk using Matplotlib.

    Panel 1 — Bar chart: top 10 most detected object classes.
    Panel 2 — Histogram: distribution of confidence scores.
    """
    if df.empty:
        print("[WARN] No detections to chart.")
        return

    counts = df["class"].value_counts().head(10)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("YOLOv8 Detection Analytics", fontsize=15, fontweight="bold")

    axes[0].bar(counts.index, counts.values, color=plt.cm.tab10.colors[:len(counts)])
    axes[0].set_title("Top Detected Classes")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].hist(df["confidence"].values, bins=20, color="steelblue", edgecolor="black")
    axes[1].set_title("Confidence Score Distribution")
    axes[1].set_xlabel("Confidence")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Chart saved -> {path}")


def print_summary(df: pd.DataFrame):
    """Print a session summary using Pandas statistics."""
    if df.empty:
        print("[INFO] No detections this session.")
        return

    print("\n" + "=" * 48)
    print("  SESSION SUMMARY")
    print("=" * 48)
    print(f"  Total detections : {len(df)}")
    print(f"  Unique classes   : {df['class'].nunique()}")
    print(f"  Mean confidence  : {df['confidence'].mean():.3f}")
    print(f"  Max confidence   : {df['confidence'].max():.3f}")
    print("\n  Top detected objects:")
    print(df["class"].value_counts().head(10).to_string(header=False))
    print("=" * 48 + "\n")
