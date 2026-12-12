# -*- coding: utf8 -*-
"""Dataset wrapper for GraphPGE: reads the SAME hdf5 files as ScPGE, plus the
'dis' dataset (real genomic coordinates of every token) that ScPGE's encode.py
already writes but never consumes."""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class GraphDataSet(Dataset):
    def __init__(self, seqs, motifs, features, expression, dis, loop=None):
        super().__init__()
        self.seq = seqs
        self.motif = motifs
        self.fea = features
        self.exp = expression
        self.dis = dis
        self.loop = loop

    def __len__(self):
        return len(self.exp)

    def __getitem__(self, index):
        sample = {
            "seq": self.seq[index],
            "motif": self.motif[index],
            "fea": self.fea[index],
            "exp": self.exp[index],
            "dis": self.dis[index].astype(np.int64),
        }
        if self.loop is not None:
            sample["loop"] = self.loop[index]
        return sample


def load_shard(path, use_loop=True):
    """Load one ScPGE shard, returning a GraphDataSet."""
    with h5py.File(path, 'r') as f:
        seq = np.array(f['seq'])
        motif = np.array(f['motif'])
        fea = np.array(f['fea'])
        exp = np.array(f['exp'])
        assert 'dis' in f, (
            "'dis' missing in {}. It is written by ScPGE code/encode.py "
            "(outputHDF5); re-run encode.py if the shard predates it.".format(path))
        dis = np.array(f['dis'])
        loop = None
        if use_loop and 'loop' in f:
            loop = np.array(f['loop'])
            loop[np.isinf(loop)] = 0
    return GraphDataSet(seq, motif, fea, exp, dis, loop)
