#!/usr/bin/env python
"""Matched-protocol EPInformer-v2 benchmark on ScPGE cCRE shards.

Uses the public EPInformer-v2 model implementation and the manuscript's exact
train/validation/test shards, labels, and cCRE-20 inputs. Because the local
ScPGE tensors encode 600-bp cCRE windows (EPInformer expects 2-kb sequence
windows), the 600-bp sequence is centered in a zero-padded 2-kb tensor. This
adaptation is recorded in every result row; it is not a verbatim reproduction
of EPInformer's original ABC pipeline.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def files_for(root: Path, split: str) -> list[str]:
    return sorted(glob.glob(str(root / f"{split}_*.hdf5")))


def arrays(path: str, ids: np.ndarray) -> tuple[np.ndarray, ...]:
    order = np.argsort(ids)
    sorted_ids = ids[order]
    restore = np.argsort(order)
    with h5py.File(path, "r") as f:
        seq = np.asarray(f["seq"][sorted_ids], dtype=np.float32)[restore].transpose(0, 2, 3, 1)
        fea = np.asarray(f["fea"][sorted_ids], dtype=np.float32)[restore]
        pos = np.asarray(f["dis"][sorted_ids], dtype=np.float32)[restore]
        y = np.asarray(f["exp"][sorted_ids], dtype=np.float32)[restore].reshape(-1)
        loop = np.asarray(f["loop"][sorted_ids], dtype=np.float32)[restore] if "loop" in f else np.zeros((len(ids), 21, 21), dtype=np.float32)
    seq = np.pad(seq, ((0, 0), (0, 0), (700, 700), (0, 0)))
    delta = np.abs(pos[:, 1:] - pos[:, :1])
    # EPInformer uses distance as a continuous per-element feature. Scale to kb
    # so the values remain numerically stable on the ScPGE coordinate tensors.
    dist = np.concatenate([np.zeros((len(ids), 1), np.float32), delta / 1000.0], axis=1)
    # ScPGE stores log10(1+RPM) tracks. Recover an activity proxy from DNase and
    # H3K27ac, then return it to a log scale, as in EPInformer's activity input.
    dn = np.expm1(np.clip(fea[:, 0, 1:, :], 0, 12) * np.log(10.0))
    ac = np.expm1(np.clip(fea[:, 2, 1:, :], 0, 12) * np.log(10.0))
    activity = np.log2(0.1 + np.sqrt(np.mean(dn * ac, axis=-1)))
    activity = np.concatenate([np.zeros((len(ids), 1), np.float32), activity.astype(np.float32)], axis=1)
    contact = np.log1p(np.maximum(loop[:, 0, :], 0))
    feat = np.stack([dist, activity, contact], axis=-1).astype(np.float32)
    return seq, feat, y


def batches(paths: list[str], batch_size: int, shuffle: bool, seed: int):
    rng = np.random.default_rng(seed)
    for path in paths:
        with h5py.File(path, "r") as f:
            n = f["seq"].shape[0]
        # Read each compressed shard once. Reopening/decompressing the same HDF5
        # chunks for every shuffled minibatch made random reads prohibitively slow.
        order = np.arange(n)
        x_all, feat_all, y_all = arrays(path, order)
        if shuffle:
            rng.shuffle(order)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            yield x_all[idx], feat_all[idx], y_all[idx]
        del x_all, feat_all, y_all


def activity_batches(paths: list[str], batch_size: int, shuffle: bool, seed: int):
    """Pretrain EPInformer sequence encoder on train/validation cCRE activity."""
    rng = np.random.default_rng(seed)
    for path in paths:
        with h5py.File(path, "r") as f:
            n = f["seq"].shape[0]
            # Chunk by genes to bound host memory. The activity target is the
            # geometric mean of DNase and H3K27ac signal, log2 transformed.
            for g0 in range(0, n, 100):
                g1 = min(n, g0 + 100)
                seq = np.asarray(f["seq"][g0:g1], dtype=np.float32)[:, :, 1:, :]
                seq = seq.transpose(0, 2, 3, 1)[:, :, 172:428, :]
                fea = np.asarray(f["fea"][g0:g1], dtype=np.float32)
                dn = np.expm1(np.clip(fea[:, 0, 1:, :], 0, 12) * np.log(10.0))
                ac = np.expm1(np.clip(fea[:, 2, 1:, :], 0, 12) * np.log(10.0))
                target = np.log2(0.1 + np.sqrt(np.mean(dn * ac, axis=-1))).astype(np.float32)
                seq = seq.reshape(-1, 256, 4)
                target = target.reshape(-1)
                valid = seq.sum(axis=(1, 2)) > 0
                seq, target = seq[valid], target[valid]
                order = np.arange(len(target))
                if shuffle:
                    rng.shuffle(order)
                for i in range(0, len(order), batch_size):
                    ids = order[i:i + batch_size]
                    yield seq[ids, np.newaxis, :, :], target[ids]


def pretrain_encoder(cell: str, tr: list[str], va: list[str], out_root: Path,
                     device: torch.device, epochs: int, seed: int,
                     predictor_factory) -> Path:
    ckpt = out_root / "EPInformer-v2" / "pretrained" / cell / f"encoder_ep{epochs}.pt"
    if ckpt.exists():
        return ckpt
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    model = predictor_factory().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-6)
    best = float("inf"); best_state = None; bad = 0
    for ep in range(1, epochs + 1):
        model.train(); train_loss = []
        for x, y in activity_batches(tr, 256, True, seed + ep):
            xt = torch.from_numpy(x).to(device); yt = torch.from_numpy(y).to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xt)
            loss = F.smooth_l1_loss(pred, yt)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            train_loss.append(float(loss.item()))
        model.eval(); val_loss = []
        with torch.no_grad():
            for x, y in activity_batches(va, 256, False, 0):
                pred = model(torch.from_numpy(x).to(device))
                val_loss.append(float(F.smooth_l1_loss(pred, torch.from_numpy(y).to(device)).item()))
        score = float(np.mean(val_loss))
        print(json.dumps({"activity_pretrain_epoch": ep,
                          "train_smooth_l1": float(np.mean(train_loss)),
                          "valid_smooth_l1": score}), flush=True)
        if score < best:
            best = score; bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    torch.save({"state_dict": best_state, "valid_smooth_l1": best,
                "target": "log2(0.1 + sqrt(mean(DNase_RPM * H3K27ac_RPM)))",
                "source": "training/validation cCRE shards only"}, ckpt)
    return ckpt


@torch.no_grad()
def evaluate(model, paths, device, batch_size):
    model.eval(); ps, ys = [], []
    for x, feat, y in batches(paths, batch_size, False, 0):
        xt = torch.from_numpy(x).to(device)
        ft = torch.from_numpy(feat).to(device)
        pred, _ = model(xt, None, ft)
        ps.append(pred.float().cpu().numpy()); ys.append(y)
    p, y = np.concatenate(ps), np.concatenate(ys)
    return {"n": int(len(y)), "pcc": float(pearsonr(y, p).statistic),
            "mae": float(np.mean(np.abs(y-p))), "mse": float(np.mean((y-p)**2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["K562", "GM12878"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--pretrain-epochs", type=int, default=8)
    ap.add_argument("--epinformer-root", type=Path, default=ROOT / "external" / "EPInformer",
                    help="path to the official EPInformer source checkout")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "Human-DATA10-LP")
    ap.add_argument("--gm-data-root", type=Path, default=ROOT / "data" / "Human-DATA10-GM-LP")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results" / "external")
    args = ap.parse_args()
    sys.path.insert(0, str(args.epinformer_root.resolve()))
    try:
        from EPInformer.models import EPInformer_v2, enhancer_predictor_256bp
    except ImportError as exc:
        raise ImportError(
            "Could not import EPInformer. Clone the official repository and pass its path "
            "with --epinformer-root."
        ) from exc
    seed_all(args.seed)
    data_root = args.data_root
    if args.cell == "GM12878" and data_root.name == "Human-DATA10-LP":
        gm_root = args.gm_data_root
        if gm_root.exists(): data_root = gm_root
    cell_root = data_root / args.cell
    tr, va, te = files_for(cell_root, "tr"), files_for(cell_root, "va"), files_for(cell_root, "te")
    if not tr or not va or not te:
        raise FileNotFoundError(f"missing split shards at {cell_root}: tr={len(tr)} va={len(va)} te={len(te)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pre_ckpt = pretrain_encoder(args.cell, tr, va, args.out_root, device,
                                args.pretrain_epochs, seed=202606 + (0 if args.cell == "K562" else 1),
                                predictor_factory=enhancer_predictor_256bp)
    # Pretraining is fixed per cell line; reseed so the main-model initialization
    # is identical whether the cached activity encoder existed beforehand or not.
    seed_all(args.seed)
    predictor = enhancer_predictor_256bp()
    pre = torch.load(pre_ckpt, map_location="cpu", weights_only=False)["state_dict"]
    predictor.load_state_dict(pre)
    encoder = predictor.encoder
    model = EPInformer_v2(n_enhancer=20, out_dim=64, n_encoder=3, head=4,
                          pre_trained_encoder=encoder, device=str(device), useBN=False,
                          usePromoterSignal=False, useFeat=False, n_extraFeat=3).to(device)
    for p in model.seq_encoder.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    out_dir = args.out_root / "EPInformer-v2" / args.cell / f"seed{args.seed}_b{args.batch_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best, best_step, bad, step = float("inf"), 0, 0, 0
    best_path = out_dir / "best.pt"
    log = out_dir / "train.jsonl"
    with log.open("w", encoding="utf-8") as lf:
        while step < args.steps and bad < args.patience:
            model.train()
            for x, feat, y in batches(tr, args.batch_size, True, args.seed + step + 1):
                xt = torch.from_numpy(x).to(device); ft = torch.from_numpy(feat).to(device)
                yt = torch.from_numpy(y).to(device)
                optimizer.zero_grad(set_to_none=True)
                pred, _ = model(xt, None, ft)
                loss = F.smooth_l1_loss(pred, yt)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 0.2); optimizer.step()
                step += 1
                if step % 250 == 0 or step >= args.steps:
                    val = evaluate(model, va, device, args.batch_size)
                    val["step"] = step; val["train_loss"] = float(loss.item())
                    lf.write(json.dumps(val) + "\n"); lf.flush()
                    print(json.dumps(val), flush=True)
                    if val["mse"] < best:
                        best, best_step, bad = val["mse"], step, 0
                        torch.save({"state_dict": model.state_dict(), "seed": args.seed,
                                    "cell": args.cell, "step": step,
                                    "adaptation": "600bp centered zero-padding to 2kb; same ScPGE cCRE-20 shards/labels/split"}, best_path)
                    else:
                        bad += 1
                    if step >= args.steps or bad >= args.patience:
                        break
                if step >= args.steps:
                    break
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    test = evaluate(model, te, device, args.batch_size)
    result = {"method": "EPInformer-v2 (public model implementation; matched-data adaptation)",
              "cell": args.cell, "seed": args.seed, "batch_size": args.batch_size,
              "steps_budget": args.steps, "best_step": best_step,
              "val_mse": best, "test": test, "n_train_shards": len(tr),
              "n_valid_shards": len(va), "n_test_shards": len(te),
              "encoder_pretraining": str(pre_ckpt),
              "input_adaptation": "cCRE-20; center-pad local 600-bp sequence windows to 2kb; activity proxy from DNase/H3K27ac log10(1+RPM); HiChIP contact from promoter-cCRE loop; no external Xpresso features; matched local log10(1+TPM) labels and chromosome split",
              "checkpoint": str(best_path)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
