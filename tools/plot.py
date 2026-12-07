"""Learning curve from runs/log.jsonl -> docs/learning.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
log = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "log.jsonl"))]
g = [r["generation"] for r in log]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for opp, label, c in (("random", "vs random mover", "#2a7ae2"), ("ab1", "vs 1-ply material search", "#f0ad4e"),
                      ("ab2", "vs 2-ply material search", "#d9534f")):
    ax[0].plot(g, [r["eval"][opp]["score"] for r in log], "-o", ms=3, color=c, label=label)
ax[0].axhline(0.5, color="k", lw=0.6, alpha=0.4)
ax[0].set_ylim(0, 1); ax[0].set_xlabel("generation"); ax[0].set_ylabel("score (win = 1, draw = 0.5)")
ax[0].set_title("strength against fixed opponents (40 games each)"); ax[0].legend(fontsize=8)
sp = [r["selfplay"] for r in log]
ax[1].plot(g, [1 - s["draws"] / s["games"] for s in sp], "-o", ms=3, color="#5cb85c", label="decisive self-play games")
ax2 = ax[1].twinx()
ax2.plot(g, [s["avg_plies"] for s in sp], "-", color="#777", label="average game length (plies)")
ax[1].set_xlabel("generation"); ax[1].set_ylim(0, 1); ax[1].set_ylabel("share of games won by someone")
ax2.set_ylabel("plies"); ax[1].set_title("self-play")
ax[1].legend(loc="upper left", fontsize=8); ax2.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "learning.png"), dpi=130)
