import math
import os
import time
from collections import defaultdict

import dgl
import numpy as np
import torch
import torch.nn as nn

from data import compute_loss, set_seed
from model import MCGHGT


@torch.no_grad()
def build_train_graph(g, train_eids):
    sup_rel = ("ingredient", "it", "target")
    rev_rel = ("target", "ti", "ingredient")
    train_eids_t = torch.as_tensor(train_eids, dtype=torch.long, device=g.device)
    tr_src, tr_dst = g.find_edges(train_eids_t, etype=sup_rel)

    graph_data = {}
    for et in g.canonical_etypes:
        if et == sup_rel:
            graph_data[et] = (tr_src, tr_dst)
        elif et == rev_rel:
            graph_data[et] = (tr_dst, tr_src)
        else:
            graph_data[et] = g.edges(etype=et)

    num_nodes = {nt: g.num_nodes(nt) for nt in g.ntypes}
    sub_g = dgl.heterograph(graph_data, num_nodes_dict=num_nodes).to(g.device)
    for nt in g.ntypes:
        sub_g.nodes[nt].data["features"] = g.nodes[nt].data["features"]
    return sub_g


def make_folds(all_pairs, num_src, num_dst, k_fold, seed, ing_smiles=None, tgt_seq=None):
    if k_fold < 2:
        raise ValueError("k_fold must be >= 2")
    ing_smiles = ing_smiles or {}
    tgt_seq = tgt_seq or {}

    ing_equiv = defaultdict(list)
    for u in range(num_src):
        key = ing_smiles.get(u, f"ing:{u}")
        ing_equiv[key].append(u)

    tgt_equiv = defaultdict(list)
    for v in range(num_dst):
        key = tgt_seq.get(v, f"tgt:{v}")
        tgt_equiv[key].append(v)

    edge_groups = defaultdict(list)
    excluded_keys = set()
    for idx, (u, v) in enumerate(all_pairs):
        u_key = ing_smiles.get(int(u), f"ing:{int(u)}")
        v_key = tgt_seq.get(int(v), f"tgt:{int(v)}")
        edge_groups[(u_key, v_key)].append(idx)
        for u_eq in ing_equiv[u_key]:
            for v_eq in tgt_equiv[v_key]:
                excluded_keys.add(int(u_eq) * num_dst + int(v_eq))

    groups = list(edge_groups.values())
    if len(groups) < k_fold:
        raise ValueError("not enough groups for k_fold")
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(groups))
    fold_buckets = [[] for _ in range(k_fold)]
    for i, g_idx in enumerate(order):
        fold_buckets[i % k_fold].extend(groups[g_idx])

    all_idx = np.arange(len(all_pairs), dtype=np.int64)
    folds = []
    for bucket in fold_buckets:
        test_mask = np.isin(all_idx, bucket)
        folds.append((all_idx[~test_mask], all_idx[test_mask]))

    return folds, np.array(sorted(excluded_keys), dtype=np.int64)


def sample_negatives(count, num_src, num_dst, excluded_keys, rng, max_attempts=1000):
    available = num_src * num_dst - len(excluded_keys)
    if available <= 0 or count > available:
        raise ValueError("not enough negative pairs")

    parts = []
    chosen = set()
    remaining = count
    for _ in range(max_attempts):
        if remaining <= 0:
            break
        draw = max(1024, remaining * 2)
        s = rng.randint(0, num_src, size=draw, dtype=np.int64)
        d = rng.randint(0, num_dst, size=draw, dtype=np.int64)
        keys = s * num_dst + d
        valid = ~np.isin(keys, excluded_keys)
        s, d, keys = s[valid], d[valid], keys[valid]
        if chosen and len(keys):
            fresh = ~np.isin(keys, np.fromiter(chosen, dtype=np.int64))
            s, d, keys = s[fresh], d[fresh], keys[fresh]
        if len(keys) == 0:
            continue
        _, first_idx = np.unique(keys, return_index=True)
        first_idx.sort()
        s, d, keys = s[first_idx], d[first_idx], keys[first_idx]
        take = min(remaining, len(keys))
        parts.append(np.column_stack((s[:take], d[:take])))
        chosen.update(keys[:take].tolist())
        remaining -= take

    if remaining > 0:
        raise RuntimeError("negative sampling failed")
    return np.concatenate(parts, axis=0)


class PairLoader:
    def __init__(self, g, pos_pairs, excluded_keys, batch_size, neg_k, seed):
        self.g = g
        self.sup_rel = ("ingredient", "it", "target")
        self.pos_pairs = np.asarray(pos_pairs, dtype=np.int64)
        self.excluded_keys = excluded_keys
        self.batch_size = batch_size
        self.neg_k = neg_k
        self.rng = np.random.RandomState(seed)

        self.num_src = g.num_nodes("ingredient")
        self.num_dst = g.num_nodes("target")
        self.num_nodes = {"ingredient": self.num_src, "target": self.num_dst}

    def _to_graph(self, pairs):
        src = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=self.g.device)
        dst = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=self.g.device)
        return dgl.heterograph({self.sup_rel: (src, dst)}, num_nodes_dict=self.num_nodes).to(self.g.device)

    def __iter__(self):
        order = np.arange(len(self.pos_pairs))
        self.rng.shuffle(order)
        for start in range(0, len(order), self.batch_size):
            pos = self.pos_pairs[order[start : start + self.batch_size]]
            neg = sample_negatives(len(pos) * self.neg_k, self.num_src, self.num_dst, self.excluded_keys, self.rng)
            yield self._to_graph(pos), self._to_graph(neg)


def train(args, hetero_graph, features, device):
    if args.k_fold < 2:
        raise ValueError("k_fold must be >= 2")
    if args.num_epochs < 1:
        raise ValueError("num_epochs must be >= 1")
    if args.batch_size < 1 or args.neg_k < 1:
        raise ValueError("batch_size and neg_k must be >= 1")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("lr must be finite and > 0")
    if not math.isfinite(args.wd) or args.wd < 0:
        raise ValueError("wd must be finite and >= 0")
    if args.lr_period < 1:
        raise ValueError("lr_period must be >= 1")
    if not math.isfinite(args.lr_decay) or not (0 < args.lr_decay <= 1):
        raise ValueError("lr_decay must be in (0, 1]")
    if not math.isfinite(args.tau) or args.tau <= 0:
        raise ValueError("tau must be finite and > 0")
    if args.log_every < 1:
        raise ValueError("log_every must be >= 1")
    for nt in hetero_graph.ntypes:
        if not torch.isfinite(hetero_graph.nodes[nt].data["features"]).all():
            raise ValueError("non-finite node features")

    set_seed(args.seed)
    sup_rel = ("ingredient", "it", "target")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    src_all, dst_all = hetero_graph.edges(etype=sup_rel)
    all_pairs = np.column_stack((src_all.cpu().numpy(), dst_all.cpu().numpy()))
    num_src = hetero_graph.num_nodes("ingredient")
    num_dst = hetero_graph.num_nodes("target")

    folds, excluded_keys = make_folds(
        all_pairs,
        num_src,
        num_dst,
        args.k_fold,
        args.seed,
        ing_smiles=features.get("ing_smiles"),
        tgt_seq=features.get("tgt_seq"),
    )

    for fold, (train_idx, _) in enumerate(folds, start=1):
        t0 = time.time()
        set_seed(args.seed + fold)

        train_g = build_train_graph(hetero_graph, train_idx)
        train_loader = PairLoader(
            train_g, all_pairs[train_idx], excluded_keys, args.batch_size, args.neg_k, args.seed + fold
        )

        model = MCGHGT(args, train_g).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_period, gamma=args.lr_decay)

        for epoch in range(1, args.num_epochs + 1):
            model.train()
            losses = []
            for pos_g, neg_g in train_loader:
                pos_s, neg_s = model(pos_g, neg_g)
                loss = compute_loss(pos_s, neg_s, sup_rel, tau=args.tau)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                losses.append(loss.item())
            scheduler.step()

            if epoch % args.log_every == 0 or epoch == args.num_epochs:
                print(f"[Fold {fold}] epoch={epoch:03d} loss={np.mean(losses):.4f}")

        state = model.state_dict()
        if any(not torch.isfinite(v).all() for v in state.values()):
            raise RuntimeError("non-finite model parameters")
        ckpt_path = os.path.join(args.checkpoint_dir, f"fold{fold}.pt")
        torch.save(state, ckpt_path)
        print(f"[Fold {fold}] finished in {time.time() - t0:.1f}s -> saved {ckpt_path}")
