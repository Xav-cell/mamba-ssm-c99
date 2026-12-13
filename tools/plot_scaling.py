"""Render 300-DPI 3-panel Mamba S6 vs Causal Attention & Selective Copying figure."""

from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    scaling = read_csv("results/mamba_vs_attn.csv")
    train = read_csv("results/selective_copy_train.csv")

    seq = [int(r["seq_len"]) for r in scaling]
    m_ms = [float(r["mamba_ms"]) for r in scaling]
    a_ms = [float(r["attn_ms"]) for r in scaling]
    m_kb = [float(r["mamba_state_kb"]) for r in scaling]
    kv_kb = [float(r["attn_kv_kb"]) for r in scaling]
    scr_kb = [float(r["attn_scratch_kb"]) for r in scaling]

    epochs = [int(r["epoch"]) for r in train]
    tr_loss = [float(r["train_loss"]) for r in train]
    te_loss = [float(r["test_loss"]) for r in train]
    te_acc = [float(r["test_acc"]) for r in train]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Latency Crossover O(N) vs O(N^2)
    ax1 = axes[0]
    ax1.plot(seq, a_ms, marker="o", lw=2.2, color="#C0392B", label="Causal Attention O(N²)")
    ax1.plot(seq, m_ms, marker="s", lw=2.2, color="#1E8449", label="Mamba S6 O(N)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(seq)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_ylim(bottom=min(min(m_ms), min(a_ms)) * 0.45, top=max(max(m_ms), max(a_ms)) * 2.8)
    ax1.set_xlabel("Sequence Length N (d=32, d_in=64, d_st=16)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Wall-Clock Latency (ms, log)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Latency Crossover: O(N) vs O(N²)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.grid(True, which="both", ls=":", alpha=0.5)
    ax1.legend(fontsize=8, loc="upper left")

    ax1.annotate(
        f"{a_ms[-1]:.1f}ms",
        (seq[-1], a_ms[-1]),
        textcoords="offset points",
        xytext=(-14, 7),
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#C0392B",
    )
    ax1.annotate(
        f"{m_ms[-1]:.1f}ms ({a_ms[-1]/m_ms[-1]:.1f}x faster)",
        (seq[-1], m_ms[-1]),
        textcoords="offset points",
        xytext=(-44, -20),
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#1E8449",
    )

    # Panel 2: Inference State / KV-Cache & Scratchpad Memory
    ax2 = axes[1]
    ax2.plot(seq, scr_kb, marker="^", lw=2.0, ls="--", color="#922B21", label="Attn O(N²) Score Matrix")
    ax2.plot(seq, kv_kb, marker="o", lw=2.2, color="#D35400", label="Attn O(N) KV-Cache")
    ax2.plot(seq, m_kb, marker="s", lw=2.2, color="#1E8449", label="Mamba O(1) State (10.0 KB)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(seq)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_ylim(bottom=min(m_kb) * 0.45, top=max(scr_kb) * 3.0)
    ax2.set_xlabel("Sequence Length N", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Memory Footprint (KB, log)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Memory: O(1) State vs O(N) KV & O(N²)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.grid(True, which="both", ls=":", alpha=0.5)
    ax2.legend(fontsize=7.8, loc="upper left")

    ax2.annotate(
        f"{scr_kb[-1]/1024.0:.0f} MB",
        (seq[-1], scr_kb[-1]),
        textcoords="offset points",
        xytext=(-16, 7),
        ha="center",
        fontsize=8,
        color="#922B21",
        fontweight="bold",
    )
    ax2.annotate(
        f"{kv_kb[-1]/1024.0:.1f} MB",
        (seq[-1], kv_kb[-1]),
        textcoords="offset points",
        xytext=(-16, 7),
        ha="center",
        fontsize=8,
        color="#D35400",
        fontweight="bold",
    )
    ax2.annotate(
        f"{m_kb[-1]:.1f} KB",
        (seq[-1], m_kb[-1]),
        textcoords="offset points",
        xytext=(-16, -13),
        ha="center",
        fontsize=8,
        color="#1E8449",
        fontweight="bold",
    )

    # Panel 3: Live Selective Copying Training Curve
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    l1 = ax3.plot(epochs, tr_loss, lw=2.0, color="#1B4F72", label="Train Loss (CE)")
    l2 = ax3.plot(epochs, te_loss, lw=2.0, ls="--", color="#5DADE2", label="Test Loss (CE)")
    l3 = ax3_r.plot(epochs, te_acc, lw=2.2, color="#1E8449", label="Test Recall Acc (%)")

    ax3.set_xlabel("Training Epoch (AdamW)", fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("Cross-Entropy Loss", fontsize=9.5, fontweight="bold", color="#1B4F72")
    ax3_r.set_ylabel("Held-Out Token Recall Accuracy (%)", fontsize=9.2, fontweight="bold", color="#1E8449")
    ax3_r.set_ylim(0, 108)
    ax3.set_title("Live Selective Copying Training", fontsize=10.5, fontweight="bold", pad=8)
    ax3.grid(True, ls=":", alpha=0.5)

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax3.legend(lines, labels, fontsize=7.8, loc="center right")

    ax3_r.annotate(
        f"{te_acc[-1]:.1f}%",
        (epochs[-1], te_acc[-1]),
        textcoords="offset points",
        xytext=(-16, -14),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1E8449",
    )

    fig.suptitle(
        "mamba-ssm-c99 — Pure ISO C99 Mamba S6 vs. Causal Attention & Selective Copying (Measured)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/mamba_vs_attention_scaling.png", dpi=300)
    plt.close(fig)
    print("Saved results/mamba_vs_attention_scaling.png")


if __name__ == "__main__":
    main()
