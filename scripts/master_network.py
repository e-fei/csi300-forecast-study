"""Daily MASTER batches, masked objectives and prediction. No source/label loader here."""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from third_party.master.master_core import MASTER


@dataclass
class Inputs:
    days: np.ndarray
    x: np.ndarray          # exchange session, symbol, normalized factor
    eligible: np.ndarray
    seq: int

    def day(self, i):
        if not self.seq-1 <= i < len(self.days):
            raise IndexError('incomplete historical calendar window')
        ids = np.flatnonzero(self.eligible[i])
        if not len(ids):
            raise ValueError('empty cross-section')
        x = self.x[i-self.seq+1:i+1, ids, :].transpose(1, 0, 2)
        return ids, torch.from_numpy(np.ascontiguousarray(x))


def make_model(cfg, width, device):
    torch.manual_seed(cfg['seed'])  # 0 is a real seed, not a false/unset value
    n = cfg['stock_features']
    return MASTER(n, width, cfg['t_heads'], cfg['s_heads'], cfg['dropout'], cfg['dropout'],
                  n, n + cfg['market_features'], cfg['beta']).to(device)


def split_dates(view, y, cfg):
    if view.days[-1] != cfg['valid_end'] or y.shape != view.eligible.shape or np.any(np.isfinite(y) & ~view.eligible):
        raise ValueError('trainer must receive only the earlier, label-aligned view')
    usable = np.isfinite(y).any(axis=1)
    out = []
    for a, b in [('first_train', 'fit_end'), ('first_valid', 'valid_end')]:
        ids = np.flatnonzero(usable & (view.days >= cfg[a]) & (view.days <= cfg[b]))
        if not len(ids):
            raise ValueError('empty training/early-stopping split')
        out.append(ids)
    return out


def one_epoch(model, view, y, dates, device, optimizer=None):
    model.train(optimizer is not None)
    total = torch.zeros((), device=device, dtype=torch.float64)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for i in dates:
            ids, x = view.day(i)
            pred = model(x.to(device))  # all names can contribute; targets cannot change its input
            target = y[i, ids]; good = np.flatnonzero(np.isfinite(target))
            if not len(good):
                raise ValueError('unexpected fully unlabelled loss date')
            loss = (pred[torch.from_numpy(good).to(device)] - torch.from_numpy(target[good]).to(device)).square().mean()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += loss.detach()
    mean = total.item() / len(dates)
    if not np.isfinite(mean):
        raise ValueError('nonfinite epoch loss')
    return mean, time.perf_counter()-t


def fit_task(view, y, cfg, task, path, log):
    run = cfg['cpu_pilot']; device = torch.device('cpu'); dates, valid = split_dates(view, y, cfg)
    model = make_model(cfg, run['width'], device); opt = torch.optim.Adam(model.parameters(), lr=run['lr'])
    rng = np.random.default_rng(cfg['seed']); best = float('inf'); best_epoch = 0; curve = []
    for e in range(1, run['max_epochs'] + 1):
        train_loss, train_s = one_epoch(model, view, y, rng.permutation(dates), device, opt)
        val_loss, val_s = one_epoch(model, view, y, valid, device)
        curve.append(dict(task=task, epoch=e, train_mse=train_loss, validation_mse=val_loss, train_s=train_s, validation_s=val_s))
        if val_loss < best:
            best, best_epoch = val_loss, e
            torch.save(model.state_dict(), path)
        log(f'{task} epoch {e}: train MSE {train_loss:.6g}, earlier-validation MSE {val_loss:.6g}; best epoch {best_epoch}')
        if e - best_epoch >= run['patience']:
            break
    frozen = make_model(cfg, run['width'], device)
    frozen.load_state_dict(torch.load(path, weights_only=True, map_location=device)); frozen.eval()
    return frozen, best_epoch, curve


@torch.inference_mode()
def predictions(view, i, models, close, symbols, cfg):
    ids, x = view.day(i)
    if len(models) != 2 or any(m.training for m in models):
        raise ValueError('two frozen inference models required')
    price_change, scores = (m(x).cpu().numpy().astype(np.float64) for m in models)
    base = close[i, ids]; price = base * (1 + price_change / cfg['price_training_units_per_return'])
    if not (np.isfinite(scores).all() and np.isfinite(price).all() and np.all(price > 0)):
        raise ValueError('invalid forecast')
    names = symbols[ids]; order = np.lexsort((names, -scores)); ranks = np.empty(len(ids), int)
    ranks[order] = np.arange(1, len(ids)+1)
    return dict(date=np.repeat(view.days[i], len(ids)), symbol=names, close_yuan=base,
                predicted_close_t5_yuan=price, rank_score=scores, rank_position=ranks)
