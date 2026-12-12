#!/usr/bin/python
# -*- coding: utf8 -*-
"""Evaluate a trained GraphPGE checkpoint on the test split (te_*.hdf5):
PCC + MAE + scatter png, mirroring ScPGE code/test.py so numbers are directly
composable with baseline/LP/KL rows of the paper tables."""
import argparse
import glob
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets_graph import load_shard
from model_graph import GenePredictionGraph


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", dest="data_dir", required=True)
    ap.add_argument("-c", dest="checkpoint", required=True,
                    help='dir containing graphpge.best.pth')
    ap.add_argument("-n", dest="name", default="K562")
    ap.add_argument("-b", dest="batch_size", type=int, default=64)
    ap.add_argument("--no-loop", dest="use_loop", action="store_false", default=True)
    ap.add_argument("--blank-loop", dest="blank_loop", action="store_true",
                    help="evaluate a loop-FED checkpoint with the loop channel zeroed, i.e. "
                         "simulate a cell line that has no HiChIP. This mirrors exactly what "
                         "EdgeFeatureBias's per-sample loop_dropout does at train time "
                         "(model_graph.py:156-159: same features, loop=0, present=0), so it is "
                         "the matched 'graceful degradation' probe. Deliberately different from "
                         "--no-loop, which drops the tensor (loop=None) and therefore also skips "
                         "the edge-bias module -- an architecture change the model never saw.")
    return ap.parse_args()


def main():
    a = get_args()
    ck = osp.join(a.checkpoint, 'graphpge.best.pth')
    blob = torch.load(ck, map_location='cpu', weights_only=False)
    margs = blob['args']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GenePredictionGraph(
        use_real_dist=margs['use_real_dist'],
        use_edge_mlp=not margs['loop_only_mult'],
        use_gate=margs['use_gate'],
        readout=margs['readout'],
        loop_edge_dropout=0.0,
        out_dim=2 if margs['loss'] == 'nb' else 1,
        topk=margs.get('topk', 0), topk_noise=margs.get('topk_noise', 0.0),
    ).to(device)
    model.load_state_dict(blob['model_state_dict'])
    model.eval()

    if a.blank_loop and not a.use_loop:
        raise SystemExit('--blank-loop needs the loop channel to exist; do not combine '
                         'with --no-loop (that path passes loop=None and skips edge_bias)')
    te_files = sorted(glob.glob(osp.join(a.data_dir, 'te_*.hdf5')))
    assert te_files, 'no te_*.hdf5 in {}'.format(a.data_dir)
    preds, trues = [], []
    with torch.no_grad():
        for path in te_files:
            ds = load_shard(path, use_loop=a.use_loop)
            if a.blank_loop:
                assert ds.loop is not None, 'no loop key in %s' % path
                ds.loop[:] = 0.0                      # zeroed AFTER loading, per shard
            for batch in DataLoader(ds, batch_size=a.batch_size, shuffle=False):
                pred, _ = model(
                    batch['seq'].float().to(device),
                    batch['motif'].float().to(device),
                    batch['fea'].float().to(device),
                    batch['dis'].to(device),
                    batch['loop'].float().to(device) if 'loop' in batch and a.use_loop else None)
                if margs['loss'] == 'nb':
                    # head outputs [log_mu_tpm, log_alpha]; put mean back on the
                    # log10(1+TPM) label scale (see losses.NBLoss)
                    mu = torch.nn.functional.softplus(pred[:, 0]) + 1e-4
                    pred = torch.log10(1.0 + mu)
                preds.append(pred.view(-1).float().cpu().numpy())
                trues.append(batch['exp'].view(-1).cpu().numpy())
    p, t = np.concatenate(preds), np.concatenate(trues)
    pr = float(np.corrcoef(p, t)[0, 1])
    mae = float(np.abs(p - t).mean())
    print('pearson: {:.3f}\tmae: {:.3f}\n'.format(pr, mae))
    # A --blank-loop run must NOT clobber the loop-fed checkpoint's own scatter/preds
    # (B_PLAN.md and the per-gene dilution analysis read those test_preds.npz files).
    sfx = '.blankloop' if a.blank_loop else ''
    out_f = osp.join(a.checkpoint, '{}_graphpge_scatter{}.png'.format(a.name, sfx))
    plt.figure(figsize=(6, 5))
    plt.scatter(t, p, s=2, alpha=0.3, linewidth=0)
    lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
    plt.plot([lo, hi], [lo, hi], 'r--', lw=1)
    plt.xlabel('log10(TPM+1) observed'); plt.ylabel('predicted')
    plt.title('{} GraphPGE test PCC={:.3f} MAE={:.3f}'.format(a.name, pr, mae))
    plt.savefig(out_f, format='png', bbox_inches='tight', dpi=300)
    os.makedirs(osp.join(a.checkpoint, 'preds'), exist_ok=True)
    np.savez(osp.join(a.checkpoint, 'preds', 'test_preds{}.npz'.format(sfx)), pred=p, true=t)
    print('wrote', out_f)


if __name__ == '__main__':
    main()
