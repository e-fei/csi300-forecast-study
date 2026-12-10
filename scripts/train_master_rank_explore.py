"""Post-hoc MASTER ranking training on the cutoff pack for one controlled trial."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from master_matrix_fit import BASE, PLAN, digest, model_for
from master_network import Inputs


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "private_runs" / "master-cutoff-20261129-a"
DEFAULT_OUT = ROOT / "private_runs" / "master-explore-20261206-a"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_fit():
    with np.load(PARENT / "cutoff" / "fit.npz", allow_pickle=False) as z:
        days, x, eligible, y = z["days"], z["x"], z["eligible"], z["y"]
    return Inputs(days, x, eligible, BASE["sequence"]), y[:, :, 1]


def epoch(model, view, y, dates, device, optimizer, rng, loss_name):
    model.train()
    total = 0.0
    started = time.perf_counter()
    for i in rng.permutation(dates):
        ids, x = view.day(int(i))
        target = y[i, ids]
        good = np.flatnonzero(np.isfinite(target))
        if not len(good):
            continue
        pred = model(x.to(device))
        index = torch.from_numpy(good).to(device)
        pred_t = pred[index]
        target_t = torch.from_numpy(target[good]).to(device)
        if loss_name == "mse":
            loss = (pred_t - target_t).square().mean()
        elif loss_name == "pairwise":
            delta_target = target_t[:, None] - target_t[None, :]
            pair_mask = torch.triu(delta_target > 0, diagonal=1)
            if not torch.any(pair_mask):
                continue
            delta_pred = pred_t[:, None] - pred_t[None, :]
            weights = delta_target[pair_mask]
            loss = (F.softplus(-delta_pred[pair_mask]) * weights).sum() / weights.sum()
        else:
            raise ValueError("unknown loss: " + loss_name)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach().cpu())
    return total / len(dates), time.perf_counter() - started


def train(seed, epochs, lr, out, loss_name):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    view, y = load_fit()
    cfg = dict(BASE, seed=seed)
    device = torch.device("cpu")
    model = model_for("full", seed, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    dates = np.flatnonzero(np.isfinite(y).any(axis=1) & (view.days >= BASE["first_train"]))
    out.mkdir(parents=True, exist_ok=True)
    weight = out / f"ranking-s{seed}-{loss_name}-e{epochs}-lr{lr:g}.pt"
    curve = []
    started = utc()
    for e in range(1, epochs + 1):
        loss, seconds = epoch(model, view, y, dates, device, optimizer, rng, loss_name)
        curve.append(dict(epoch=e, train_loss=loss, train_s=seconds))
        torch.save(model.state_dict(), weight)
        print(f"EPOCH {utc()} seed={seed} {e}/{epochs} loss={loss:.8f} seconds={seconds:.1f}", flush=True)
    meta = dict(
        run_id="master-explore-20261206-a",
        parent="master-cutoff-20261129-a",
        task="ranking",
        seed=seed,
        epochs=epochs,
        lr=lr,
        loss=loss_name,
        backend="Mac CPU",
        start_utc=started,
        end_utc=utc(),
        fit_days=int(len(dates)),
        fit_rows=int(np.isfinite(y[dates]).sum()),
        weights_sha256=digest(weight),
        curve=curve,
        input_sha256=digest(PARENT / "cutoff" / "fit.npz"),
        code_sha256={
            "scripts/train_master_rank_explore.py": digest(ROOT / "scripts" / "train_master_rank_explore.py"),
            "scripts/master_network.py": digest(ROOT / "scripts" / "master_network.py"),
            "third_party/master/master_core.py": digest(ROOT / "third_party" / "master" / "master_core.py"),
        },
    )
    (out / f"ranking-s{seed}-{loss_name}-e{epochs}-lr{lr:g}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--loss", choices=("mse", "pairwise"), default="mse")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    train(args.seed, args.epochs, args.lr, args.out, args.loss)
