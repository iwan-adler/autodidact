"""The AlphaZero loop: self-play -> train -> evaluate, repeated. Resumable.

    python tools/loop.py --generations 20 --games 400 --sims 200

Generation 0 plays with a blank network (uniform priors, value 0): it knows
only the rules. Every later generation learns only from its own games.
Progress is appended to runs/log.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "runs")
BIN = os.path.join(ROOT, "target", "release", "autodidact")


def sh(*args):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, check=True)
    return r.stdout.strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--window", type=int, default=4, help="train on the last N generations of games")
    ap.add_argument("--eval-games", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    log = os.path.join(RUNS, "log.jsonl")
    for g in range(a.generations):
        net = "blank" if g == 0 else os.path.join(RUNS, f"net{g}.bin")
        data = os.path.join(RUNS, f"gen{g}.bin")
        if os.path.exists(os.path.join(RUNS, f"net{g + 1}.bin")):
            continue  # already done
        t = time.time()
        sp = json.loads(sh(BIN, "selfplay", "--net", net, "--games", a.games, "--sims", a.sims,
                           "--out", data, "--seed", g + 1))
        files = [os.path.join(RUNS, f"gen{i}.bin") for i in range(max(0, g - a.window + 1), g + 1)]
        init = [] if g == 0 else ["--init", os.path.join(RUNS, f"net{g}.pt")]
        tr = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "train.py"), "--data", *files, *init,
                             "--out", os.path.join(RUNS, f"net{g + 1}")], capture_output=True, text=True, check=True)
        new = os.path.join(RUNS, f"net{g + 1}.bin")
        ev = {}
        for opp in ("random", "ab1", "ab2"):
            ev[opp] = json.loads(sh(BIN, "match", "--a", new, "--b", opp, "--games", a.eval_games,
                                    "--sims", a.sims, "--seed", 100 + g))
        ev["previous"] = json.loads(sh(BIN, "match", "--a", new, "--b", net, "--games", a.eval_games,
                                       "--sims", a.sims, "--seed", 200 + g))
        rec = {"generation": g + 1, "selfplay": sp, "train": tr.stdout.strip().splitlines()[-1],
               "eval": ev, "seconds": round(time.time() - t, 1)}
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"gen {g + 1}: " + ", ".join(f"{k} {v['score']:.2f}" for k, v in ev.items())
              + f"  (self-play {sp['white_wins']}-{sp['draws']}-{sp['black_wins']}, {rec['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
