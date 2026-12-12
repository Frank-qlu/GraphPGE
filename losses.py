# -*- coding: utf8 -*-
"""Training objectives for GraphPGE.

ScPGE uses MSE on log10(1+TPM) (Eq. 2). We keep that and additionally offer a
negative-binomial NLL on the TPM-scale target (10**y - 1), which models the
count-like noise structure of expression data; the head then predicts
(log_mu, log_alpha). Used as a drop-in criterion with the same signature.
"""
import numpy as np
import torch
import torch.nn as nn


class MSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criteria = nn.MSELoss()

    def forward(self, prediction, target):
        return self.criteria(prediction.view(-1), target.view(-1))


class NBLoss(nn.Module):
    """Target y is log10(1+TPM); model outputs [log_mu, log_alpha] (N*2)."""
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def tpm(self, y):
        return torch.clamp(10 ** y - 1.0, min=0.0)

    def forward(self, prediction, target):
        log_mu = prediction[:, 0]
        alpha = F_softplus(prediction[:, 1])                     # overdispersion
        y = self.tpm(target.view(-1))
        mu = F_softplus(log_mu) + self.eps
        # NB logpmf with mean mu, variance mu + alpha*mu^2
        r = 1.0 / alpha
        logp = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
                + r * torch.log(r / (r + mu)) + y * torch.log(mu / (r + mu)))
        return -logp.mean()


def F_softplus(x):
    return torch.nn.functional.softplus(x) + 1e-4
