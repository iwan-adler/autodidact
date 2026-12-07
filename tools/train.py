"""Train the network on self-play games and export it for the Rust engine.

    python tools/train.py --data runs/gen0.bin runs/gen1.bin --init runs/net1.pt --out runs/net2

Writes net2.pt (PyTorch state) and net2.bin (raw float32 weights for Rust).
Loss = cross-entropy between the policy and the MCTS visit distribution over
legal moves + squared error between the value and the game result.
"""
import argparse
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUTS, H1, H2, POLICY = 772, 256, 128, 4096
MAXF, MAXP = 40, 128


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.EmbeddingBag(INPUTS + 1, H1, mode="sum", padding_idx=INPUTS)
        self.b1 = nn.Parameter(torch.zeros(H1))
        self.fc = nn.Linear(H1, H2)
        self.value = nn.Linear(H2, 1)
        # policy weights are looked up per legal move instead of computing all 4096 logits
        self.policy_w = nn.Embedding(POLICY, H2)
        self.policy_b = nn.Embedding(POLICY, 1)
        nn.init.normal_(self.policy_w.weight, std=0.02)
        nn.init.zeros_(self.policy_b.weight)
        nn.init.normal_(self.inp.weight, std=0.05)
        with torch.no_grad():
            self.inp.weight[INPUTS].zero_()

    def forward(self, feats, moves):
        h = F.relu(self.inp(feats) + self.b1)
        h = F.relu(self.fc(h))
        logits = (self.policy_w(moves) * h[:, None, :]).sum(-1) + self.policy_b(moves).squeeze(-1)
        return torch.tanh(self.value(h)).squeeze(-1), logits

    def export(self, path):
        parts = [self.inp.weight[:INPUTS], self.b1, self.fc.weight, self.fc.bias,
                 self.value.weight.view(-1), self.value.bias, self.policy_w.weight, self.policy_b.weight.view(-1)]
        with open(path, "wb") as f:
            for p in parts:
                f.write(p.detach().float().contiguous().numpy().astype("<f4").tobytes())


def load(paths):
    feats, pidx, pval, z = [], [], [], []
    for path in paths:
        b = open(path, "rb").read()
        at = 0
        while at < len(b):
            nf, npol = b[at], b[at + 1]
            zz = struct.unpack_from("<f", b, at + 2)[0]
            at += 6
            f = np.frombuffer(b, "<u2", nf, at); at += 2 * nf
            pol = np.frombuffer(b, np.dtype([("i", "<u2"), ("p", "<f4")]), npol, at); at += 6 * npol
            ff = np.full(MAXF, INPUTS, np.int64); ff[:nf] = f
            pi = np.zeros(MAXP, np.int64); pv = np.full(MAXP, -1.0, np.float32)
            pi[:npol] = pol["i"]; pv[:npol] = pol["p"]
            feats.append(ff); pidx.append(pi); pval.append(pv); z.append(zz)
    return (torch.tensor(np.array(feats)), torch.tensor(np.array(pidx)),
            torch.tensor(np.array(pval)), torch.tensor(np.array(z, np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--init")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)  # small model: more threads only add overhead
    feats, pidx, pval, z = load(a.data)
    net = Net()
    if a.init:
        net.load_state_dict(torch.load(a.init))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    n = len(z)
    for epoch in range(a.epochs):
        perm = torch.randperm(n)
        tot = [0.0, 0.0]
        for s in range(0, n, a.batch):
            i = perm[s:s + a.batch]
            v, logits = net(feats[i], pidx[i])
            legal = pval[i] >= 0
            lg = logits.masked_fill(~legal, -1e9)
            p_loss = -(pval[i].clamp(min=0) * F.log_softmax(lg, 1)).sum(1).mean()
            v_loss = F.mse_loss(v, z[i])
            opt.zero_grad()
            (p_loss + v_loss).backward()
            opt.step()
            tot[0] += p_loss.item() * len(i); tot[1] += v_loss.item() * len(i)
        print(f"epoch {epoch}: {n} positions, policy loss {tot[0] / n:.3f}, value loss {tot[1] / n:.3f}", flush=True)
    torch.save(net.state_dict(), a.out + ".pt")
    net.export(a.out + ".bin")


if __name__ == "__main__":
    main()
