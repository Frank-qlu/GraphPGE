#!/usr/bin/python
# -*- coding: utf8 -*-
"""GraphPGE trainer: same lr schedule / early-stopping protocol as ScPGE
train.py, but every shard also supplies 'dis' (real genomic coordinates) and,
optionally, 'loop'. Evaluate with PCC/MAE on the validation shards."""
import argparse
import glob
import os
import os.path as osp
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from datasets_graph import load_shard
from losses import MSELoss, NBLoss
from model_graph import GenePredictionGraph


def get_args():
    parser = argparse.ArgumentParser(description="Graph transformer for GEL")
    parser.add_argument("-d", dest="data_dir", type=str, required=True,
                        help="shard dir containing tr_*.hdf5 / va_*.hdf5")
    parser.add_argument("-c", dest="checkpoint", type=str, required=True)
    parser.add_argument("-b", dest="batch_size", type=int, default=64)
    parser.add_argument("--no-loop", dest="use_loop", action="store_false",
                        default=True, help="ablation: ignore HiChIP edges")
    parser.add_argument("--loop-only-mult", dest="loop_only_mult", action="store_true",
                        help="ablation A2: no additive edge bias (loop ignored by model)")
    parser.add_argument("--index-bias", dest="use_real_dist", action="store_false",
                        default=True, help="ablation A1: ScPGE T5 index bias")
    parser.add_argument("--no-gate", dest="use_gate", action="store_false", default=True)
    parser.add_argument("--readout", choices=['query', 'middle'], default='query')
    parser.add_argument("--topk", type=int, default=0,
                        help="hard top-k node selection (0=soft gate only); "
                             "promoter row always kept")
    parser.add_argument("--topk-noise", dest="topk_noise", type=float, default=0.0,
                        help="uniform noise on gate scores during training "
                             "(exploration for the hard cut)")
    parser.add_argument("--loss", choices=['mse', 'nb'], default='mse')
    parser.add_argument("--steps", dest="train_step", type=int, default=8000)
    parser.add_argument("--lr-up", type=float, default=1e-3)
    parser.add_argument("--lr-low", type=float, default=1e-6)
    parser.add_argument("--pre-step", type=int, default=5000)
    parser.add_argument("--eval-step", type=int, default=1000)
    parser.add_argument("--ema", type=float, default=0.0,
                        help="EMA decay for weights+BN buffers (0=off, try "
                             "0.999); validation and the saved best ckpt use "
                             "the EMA copy — stabilises checkpoint choice")
    parser.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--seed", type=int, default=666)
    return parser.parse_args()


class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_kwargs = dict(
            use_real_dist=args.use_real_dist,
            use_edge_mlp=not args.loop_only_mult,
            use_gate=args.use_gate,
            readout=args.readout,
            loop_edge_dropout=0.5 if args.use_loop else 0.0,
            topk=args.topk, topk_noise=args.topk_noise,
        )
        if args.loss == 'nb':
            model_kwargs['out_dim'] = 2
        self.model = GenePredictionGraph(**model_kwargs).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=args.lr_low,
                                     weight_decay=args.wd)
        self.criterion = NBLoss() if args.loss == 'nb' else MSELoss()
        self.best = float('inf')
        self.step = 0
        self.ema = None                                           # lazy clone
        self.tr_files = sorted(glob.glob(osp.join(args.data_dir, 'tr_*.hdf5')))
        self.va_files = sorted(glob.glob(osp.join(args.data_dir, 'va_*.hdf5')))
        assert self.tr_files, "no tr_*.hdf5 in {}".format(args.data_dir)
        os.makedirs(args.checkpoint, exist_ok=True)

    # ---- lr schedule identical to ScPGE train.py --------------------------
    def _increase_lr(self):
        a = self.args
        frac = min(1.0, self.step / max(1, a.pre_step))
        lr = a.lr_low + (a.lr_up - a.lr_low) * frac
        for g in self.optimizer.param_groups:
            g['lr'] = lr

    def _decrease_lr(self):
        a = self.args
        frac = min(1.0, (self.step - a.pre_step) / max(1, a.train_step - a.pre_step))
        lr = max(a.lr_low, (1.0 - frac) * a.lr_up)
        for g in self.optimizer.param_groups:
            g['lr'] = lr

    def _to(self, batch):
        out = {
            "seq": batch["seq"].float().to(self.device),
            "motif": batch["motif"].float().to(self.device),
            "fea": batch["fea"].float().to(self.device),
            "exp": batch["exp"].float().to(self.device),
            "dis": batch["dis"].to(self.device),
            "loop": batch["loop"].float().to(self.device) if "loop" in batch else None,
        }
        if self.args.loop_only_mult or not self.args.use_loop:
            out["loop"] = None
        return out

    def _ema_update(self):
        d = self.args.ema
        if self.ema is None:
            self.ema = {k: v.detach().clone()
                        for k, v in self.model.state_dict().items()}
            return
        for k, v in self.model.state_dict().items():
            e = self.ema[k]
            if v.dtype.is_floating_point:
                e.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:                                     # int buffers: copy
                e.copy_(v.detach())

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        backup = None
        if self.args.ema > 0 and self.ema is not None:
            backup = {k: v.detach().clone()
                      for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(self.ema)
        preds, trues, losses = [], [], []
        for path in self.va_files:
            ds = load_shard(path, use_loop=self.args.use_loop)
            loader = DataLoader(ds, batch_size=self.args.batch_size, shuffle=False)
            for batch in loader:
                b = self._to(batch)
                pred, _ = self.model(b["seq"], b["motif"], b["fea"], b["dis"], b["loop"])
                loss = self.criterion(pred, b["exp"])
                losses.append(loss.item())
                if self.args.loss == 'nb':
                    mu = torch.nn.functional.softplus(pred[:, 0]) + 1e-4
                    pred = torch.log10(1.0 + mu)
                preds.append(pred.view(-1).float().cpu().numpy())
                trues.append(b["exp"].view(-1).cpu().numpy())
        p = np.concatenate(preds)
        t = np.concatenate(trues)
        if backup is not None:                                    # raw weights back
            self.model.load_state_dict(backup)
        self.model.train()
        return float(np.mean(losses)), float(np.corrcoef(p, t)[0, 1]), \
            float(np.abs(p - t).mean())

    def train(self):
        a = self.args
        self.model.train()
        epoch = 0
        while self.step <= a.train_step:
            for path in self.tr_files:
                ds = load_shard(path, use_loop=a.use_loop)
                loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True)
                for batch in loader:
                    if self.step <= a.pre_step and self.step % 100 == 0:
                        self._increase_lr()
                    if self.step > a.pre_step and self.step % 100 == 0:
                        self._decrease_lr()
                    b = self._to(batch)
                    self.optimizer.zero_grad()
                    pred, _ = self.model(b["seq"], b["motif"], b["fea"], b["dis"], b["loop"])
                    loss = self.criterion(pred, b["exp"])
                    if np.isnan(loss.item()):
                        raise ValueError("loss is nan while training")
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 0.2)
                    self.optimizer.step()
                    if a.ema > 0:
                        self._ema_update()
                    self.step += 1
                    if self.step % a.eval_step == 0:
                        lv, pcc, mae = self.validate()
                        print("step/{}--loss_val/{:.3f}--PCC/{:.3f}--MAE/{:.3f}".format(
                            self.step, lv, pcc, mae))
                        if lv < self.best:
                            self.best = lv
                            state = self.ema if (a.ema > 0 and self.ema) \
                                else self.model.state_dict()
                            torch.save({'model_state_dict':
                                        {k: v.detach().clone() for k, v in state.items()},
                                        'args': vars(a)},
                                       osp.join(a.checkpoint, 'graphpge.best.pth'))
                    if self.step > a.train_step:
                        print("Early stop. best val loss {:.3f}".format(self.best))
                        return self.best
            epoch += 1


def main():
    args = get_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    Trainer(args).train()


if __name__ == "__main__":
    main()
