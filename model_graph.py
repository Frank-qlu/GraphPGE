# -*- coding: utf8 -*-
"""
GraphPGE: a graph transformer over gene-centric cCRE subgraphs.

Improvement of ScPGE (GenePredictionT5, Zhang et al., Genome Research 2026).
The feature-learning CNN stems are kept IDENTICAL to the baseline so that all
gains are attributable to the interaction-learning module (fair ablation).

Replacements vs. baseline (all toggleable via constructor flags):
  1. T5 bias on token INDEX  ->  bias on REAL genomic distance (uses the `dis`
     tensor that ScPGE's encode.py already stores but never reads).
  2. multiplicative exp(loop) gate / KL loss  ->  additive learned edge-feature
     MLP bias with edge-modality dropout (graceful degradation without HiChIP).
  3. dense attention over all tokens  ->  learned relevance gating (targets the
     m-scaling failure, paper Fig.2D).
  4. middle-row readout  ->  gene-query attention pooling (optional).
  5. padded cCRE tokens (zero one-hot) were attended to by the baseline  ->
     key padding mask (free fix; flag-controlled).
  6. NEW topk>0: HARD node selection — after the stem, score every valid cCRE
     with the RelevanceGate, keep only the top-k (promoter row always kept)
     and mask the rest out of attention keys AND out of the query readout.
     The soft logsigmoid gate alone did not stop m-scaling dilution
     (cCRE-200: GraphPGE 0.706@12k vs KL 0.768@12k); hard top-k makes the
     effective context size constant in m. During training `topk_noise`
     (uniform [0,eps) added to scores before ranking) keeps pruned nodes
     exploreable so the gate gets gradient on both sides of the cut.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- features --
# Identical to ScPGE/model.py (Rconv_block + stems + conv tower).
class Rconv_block(nn.Module):
    def __init__(self, out_channel, kernel_size=1, bias=False):
        super().__init__()
        padding = kernel_size // 2
        self.conv_block = nn.Sequential(
            nn.BatchNorm2d(out_channel),
            nn.GELU(),
            nn.Conv2d(out_channel, out_channel, kernel_size=kernel_size,
                      padding=padding, bias=bias),
        )

    def forward(self, x):
        return x + self.conv_block(x)


class FeatureStem(nn.Module):
    """Multimodal CNN front-end; shapes/params identical to GenePredictionT5."""
    def __init__(self, motiflen=30, fea_dim=4, out_channel=128, tower_num=3):
        super().__init__()
        part = 3
        self.stem_seq = nn.Sequential(
            nn.Conv2d(4, out_channel, kernel_size=(1, motiflen)),
            Rconv_block(out_channel, kernel_size=1, bias=False),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(p=0.2),
        )
        self.stem_motif = nn.Sequential(
            nn.Conv2d(1, out_channel, kernel_size=(1, motiflen)),
            Rconv_block(out_channel, kernel_size=1, bias=False),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(p=0.2),
        )
        self.stem_fea = nn.Sequential(
            nn.Conv2d(fea_dim, out_channel, kernel_size=(1, motiflen)),
            Rconv_block(out_channel, kernel_size=1, bias=False),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(p=0.2),
        )
        self.conv_tower = nn.ModuleList([nn.Sequential(
            nn.BatchNorm2d(out_channel * part),
            nn.GELU(),
            nn.Conv2d(out_channel * part, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            Rconv_block(out_channel, kernel_size=1, bias=False),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=0.2),
        )] + [nn.Sequential(
            nn.BatchNorm2d(out_channel),
            nn.GELU(),
            nn.Conv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            Rconv_block(out_channel, kernel_size=1, bias=False),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=0.2),
        ) for _ in range(tower_num)])
        self.projection = nn.Sequential(
            nn.Linear(8 * out_channel, 256),
            nn.Dropout(p=0.2),
        )

    def forward(self, seq, motif, fea):
        """seq/motif/fea as in ScPGE: N*C*M*L. Returns N*M*d_model."""
        x_seq = self.stem_seq(seq)
        x_motif = self.stem_motif(motif)
        x_fea = self.stem_fea(fea)
        x = torch.cat((x_seq, x_motif, x_fea), dim=1)
        for module in self.conv_tower:
            x = module(x)
        x = x.permute(0, 2, 1, 3)                      # N*M*C*L'
        x = x.contiguous().view(x.size(0), x.size(1), -1)
        return self.projection(x)                      # N*M*256


# ------------------------------------------------------------- edge priors --
class GenomicDistanceBias(nn.Module):
    """Per-head additive bias learned from the REAL signed genomic distance
    between token i (query) and token j (key), log-bucketed.
    Replaces ScPGE's T5 bias over token *indices* (model.py:272)."""
    def __init__(self, num_buckets=64, max_log_bp=5.5, n_heads=4):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_log_bp = max_log_bp
        # 3 directions (left / zero / right) x num_buckets
        self.embedding = nn.Embedding(3 * num_buckets, n_heads)

    def bucketize(self, delta_bp):
        log_d = torch.log10(1.0 + delta_bp.abs().float())
        idx = (log_d / self.max_log_bp).clamp(0, 1) * (self.num_buckets - 1)
        idx = idx.long()
        direction = (delta_bp > 0).long() + (delta_bp < 0).long()  # 0 zero, 1 right, 2 left
        return direction * self.num_buckets + idx

    def forward(self, pos):
        """pos: N*M genomic coordinates. Returns N*H*M*M."""
        delta = pos.unsqueeze(-1) - pos.unsqueeze(-2)              # N*M*M
        buckets = self.bucketize(delta)
        bias = self.embedding(buckets)                              # N*M*M*H
        return bias.permute(0, 3, 1, 2).contiguous()


class EdgeFeatureBias(nn.Module):
    """Additive per-head attention bias from continuous edge features:
    [signed-normalized log distance, loop strength, loop-present flag].
    Replaces ScPGE-LP's exp(loop) multiplication and ScPGE-KL's hand-crafted
    exp(-|x|/2) prior; `loop_dropout` randomly blanks the loop channels so the
    model degrades gracefully in cell types without HiChIP data."""
    def __init__(self, n_heads=4, hidden=32, loop_dropout=0.5):
        super().__init__()
        self.loop_dropout = loop_dropout
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_heads),
        )

    def forward(self, delta_bp, loop):
        """delta_bp: N*M*M signed; loop: N*M*M (log10(1+counts), 0 = absent).
        Returns N*H*M*M."""
        signed_log = torch.sign(delta_bp.float()) * \
            torch.log10(1.0 + delta_bp.abs().float()) / 6.0        # ~[-1, 1]
        f_loop = loop
        if self.training and self.loop_dropout > 0:
            keep = (torch.rand_like(f_loop[:, 0, 0]) > self.loop_dropout)
            keep = keep.to(f_loop.dtype).view(-1, 1, 1)
            f_loop = f_loop * keep
        present = (f_loop > 0).to(f_loop.dtype)
        feats = torch.stack((signed_log, f_loop, present), dim=-1)  # N*M*M*3
        bias = self.mlp(feats)                                      # N*M*M*H
        return bias.permute(0, 3, 1, 2).contiguous()


# ------------------------------------------------------------ graph layers --
class GraphAttentionLayer(nn.Module):
    def __init__(self, d_model, n_head, dim_feedforward, dropout=0.1):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.fc_query = nn.Linear(d_model, d_model, bias=False)
        self.fc_key = nn.Linear(d_model, d_model, bias=False)
        self.fc_value = nn.Linear(d_model, d_model, bias=False)
        self.fc_out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model), nn.Dropout(dropout),
        )

    def _split(self, x):
        return x.view(*x.shape[:-1], self.n_head, self.d_k).transpose(-3, -2)

    def forward(self, x, bias, key_mask):
        """x: N*M*d, bias: N*H*M*M, key_mask: N*1*1*M (additive, -inf = pad)."""
        h = self.norm1(x)
        q, k, v = self._split(self.fc_query(h)), self._split(self.fc_key(h)), \
            self._split(self.fc_value(h))
        attn = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_k)
        attn = attn + bias + key_mask
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(self.dropout(attn), v)
        out = out.transpose(-3, -2).reshape(*x.shape[:-1], -1)
        x = x + self.dropout(self.fc_out(out))
        x = x + self.ffn(self.norm2(x))
        return x, attn


class RelevanceGate(nn.Module):
    """Per-node learned importance gate. Gate logits are added to the
    attention key bias, softly pruning irrelevant cCREs (fix for the m-scaling
    failure of ScPGE, Fig.2D)."""
    def __init__(self, d_model, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.mlp(x)                                          # N*M*1


# ------------------------------------------------------------------- model --
class GenePredictionGraph(nn.Module):
    def __init__(self, motiflen=30, fea_dim=4, n_layer=4, n_head=4, d_model=256,
                 use_real_dist=True, use_edge_mlp=True, use_gate=True,
                 loop_edge_dropout=0.5, readout='query', mask_self=False,
                 mask_padding=True, out_dim=1, topk=0, topk_noise=0.0):
        super().__init__()
        self.use_real_dist = use_real_dist
        self.use_edge_mlp = use_edge_mlp
        self.use_gate = use_gate
        # Hard node selection: keep only the topk highest-gate cCREs (+ the
        # promoter anchor row). The soft logsigmoid gate alone was shown to be
        # insufficient at cCRE-200 (val curve flat from 2k steps; 0.706@12k vs
        # baseline KL 0.768@12k) — attention over ~200 keys dilutes signal
        # instead of selecting. Selection is scored by the RelevanceGate after
        # the stem and applied to attention keys and to the readout pooling.
        self.topk = int(topk or 0)
        self.topk_noise = float(topk_noise or 0.0)
        if self.topk > 0 and not use_gate:
            raise ValueError("--topk needs the relevance gate for scoring")
        self.readout = readout            # 'query' | 'middle'
        self.mask_self = mask_self        # True reproduces ScPGE's diagonal -inf
        self.mask_padding = mask_padding
        self.n_head = n_head

        self.stem = FeatureStem(motiflen=motiflen, fea_dim=fea_dim)
        if self.use_real_dist:
            self.dist_bias = GenomicDistanceBias(num_buckets=64, max_log_bp=5.5,
                                                 n_heads=n_head)
        else:  # ablation A1: fall back to ScPGE's index-based T5 bias
            self.index_bias = nn.Embedding(64, n_head)
        if self.use_edge_mlp:
            self.edge_bias = EdgeFeatureBias(n_heads=n_head,
                                             loop_dropout=loop_edge_dropout)
        if self.use_gate:
            self.gate = RelevanceGate(d_model)
        self.layers = nn.ModuleList([
            GraphAttentionLayer(d_model, n_head, d_model * 4, dropout=0.1)
            for _ in range(n_layer)
        ])
        self.layer_norm = nn.LayerNorm(d_model)
        if self.readout == 'query':
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_dim = out_dim
        self.fc = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(p=0.1),
            nn.Linear(64, out_dim),
        )
        self.activation = nn.Softplus()

    def _index_bucket(self, M, device):
        """ScPGE-style T5 relative-position buckets over token indices."""
        pos = torch.arange(M, device=device)
        rel = pos.unsqueeze(-1) - pos.unsqueeze(-2)
        # simple half-log bucketing mirroring RelativePositionBias
        abs_rel = rel.abs().float()
        max_exact = 8
        small = (abs_rel < max_exact).float() * abs_rel
        large = max_exact + torch.log(abs_rel.clamp(min=1) / max_exact) / \
            math.log(64.0 / max_exact) * (32 - max_exact)
        idx = torch.where(abs_rel < max_exact, small, large.clamp(max=63))
        idx = idx.long() + (rel < 0).long() * 32
        return idx.clamp(max=63)

    def forward(self, seq, motif, fea, dis, loop=None, return_attn=False):
        """
        seq/motif/fea: N*C*M*L as in ScPGE.
        dis: N*M real genomic coordinates (cCRE midpoints / gene TSS) already
             stored in ScPGE hdf5 files as dataset 'dis'.
        loop: N*M*M chromatin-loop matrix (log10(1+counts)), optional.
        """
        N, _, M, L = seq.size()
        x = self.stem(seq, motif, fea)                            # N*M*d

        # padding mask: baseline pads missing cCREs with 'N' (all-zero one-hot)
        valid = seq.abs().sum(dim=(1, 3)) > 0                     # N*M
        gate_logits = self.gate(x).squeeze(-1) if self.use_gate else None

        # ---- hard top-k node selection (topk=0 keeps the old soft-only path)
        keep = valid
        if self.topk > 0:
            if gate_logits is None:                               # gated off at
                raise RuntimeError("topk needs use_gate")         # construction
            score = gate_logits.masked_fill(~valid, -float('inf'))
            if self.training and self.topk_noise > 0:
                score = score + torch.rand_like(score) * self.topk_noise
            k = max(1, min(self.topk, M - 1))
            idx = score.topk(k, dim=1).indices                    # N*k
            keep = torch.zeros_like(valid)
            keep.scatter_(1, idx, True)
            keep = keep & valid                                   # -inf ties out
            keep[:, M // 2] = True                                # promoter anchor
        key_mask = torch.zeros(N, 1, 1, M, device=x.device, dtype=x.dtype)
        if self.mask_padding:
            key_mask = key_mask.masked_fill(~keep.unsqueeze(1).unsqueeze(1),
                                            torch.finfo(x.dtype).min)
        if self.mask_self:
            eye = (torch.eye(M, device=x.device) > 0)
            key_mask = key_mask - 1e9 * eye.to(x.dtype).unsqueeze(0).unsqueeze(0)

        # edge bias (shared across layers, like the baseline's rp_bias)
        delta = dis.unsqueeze(-1) - dis.unsqueeze(-2)             # N*M*M
        bias = 0.0
        if self.use_real_dist:
            bias = bias + self.dist_bias(dis)
        else:
            bias = bias + self.index_bias(self._index_bucket(M, x.device)) \
                .permute(2, 0, 1).unsqueeze(0)
        if self.use_edge_mlp and loop is not None:
            bias = bias + self.edge_bias(delta, loop)

        if self.use_gate:
            bias = bias + F.logsigmoid(gate_logits)[:, None, None, :]

        attn_store = []
        for layer in self.layers:
            x, attn = layer(x, bias, key_mask)
            if return_attn:
                attn_store.append(attn)

        x = self.layer_norm(x)
        gene = x[:, M // 2]                                       # N*d
        if self.readout == 'query':
            q = self.q_proj(gene).unsqueeze(-2)                   # N*1*d
            k = self.k_proj(x).transpose(-1, -2)                  # N*d*M
            v = self.v_proj(x)                                    # N*M*d
            logits = torch.matmul(q, k) / math.sqrt(x.size(-1))   # N*1*M
            if self.mask_padding:
                logits = logits.masked_fill(~keep.unsqueeze(1),
                                            torch.finfo(x.dtype).min)
            attn = F.softmax(logits, dim=-1)
            gene = torch.matmul(attn, v).squeeze(-2) + gene       # N*d
        out = self.fc(gene)                                       # N*out_dim
        if self.out_dim == 1:
            out = self.activation(out)                            # Softplus for MSE
        return (out, attn_store) if return_attn else (out, None)
