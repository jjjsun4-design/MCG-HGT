import os
import time

import dgl
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

from data import compute_loss, set_seed
from model import MCGHGT


@torch.no_grad()
def build_train_graph(g, train_eids):
    """Build message-passing graph keeping only training it/ti edges."""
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


def sample_unique_negatives(count, num_src, num_dst, excluded_keys, rng):
    """Sample unique negative (ingredient, target) pairs outside excluded_keys."""
    parts = []
    chosen = set()
    remaining = count
    while remaining > 0:
        draw = max(1024, remaining * 2)
        s = rng.randint(0, num_src, size=draw)
        d = rng.randint(0, num_dst, size=draw)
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
    return np.concatenate(parts, axis=0)


class PairLoader:
    def __init__(self, g, pos_pairs, batch_size, neg_k=1, excluded_keys=None, fixed_neg=None, shuffle=False, seed=0):
        self.g = g
        self.sup_rel = ("ingredient", "it", "target")
        self.pos_pairs = np.asarray(pos_pairs, dtype=np.int64)
        self.batch_size = batch_size
        self.neg_k = neg_k
        self.excluded_keys = excluded_keys
        self.fixed_neg = None if fixed_neg is None else np.asarray(fixed_neg, dtype=np.int64)
        self.shuffle = shuffle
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
        if self.shuffle:
            self.rng.shuffle(order)
        for start in range(0, len(order), self.batch_size):
            pos = self.pos_pairs[order[start : start + self.batch_size]]
            if self.fixed_neg is not None:
                neg = self.fixed_neg[start * self.neg_k : (start + len(pos)) * self.neg_k]
            else:
                neg = sample_unique_negatives(
                    len(pos) * self.neg_k, self.num_src, self.num_dst, self.excluded_keys, self.rng
                )
            yield self._to_graph(pos), self._to_graph(neg)


def select_threshold(y_true, y_score):
    """Find optimal classification threshold on validation predictions via Youden's J."""
    order = np.argsort(-y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    ends = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])

    tp = np.cumsum(y_sorted)[ends]
    fp = (ends + 1) - tp
    sen = tp / np.sum(y_true == 1)
    spe = (np.sum(y_true == 0) - fp) / np.sum(y_true == 0)
    return float(s_sorted[ends[int(np.argmax(sen + spe - 1.0))]])


def compute_metrics(y_true, y_score, threshold):
    auroc = roc_auc_score(y_true, y_score)
    auprc = average_precision_score(y_true, y_score)

    pred = (y_score >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))

    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else 0.0
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0

    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "accuracy": float((tp + tn) / len(y_true)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1),
        "mcc": float(mcc),
    }


@torch.no_grad()
def predict(model, loader):
    model.eval()
    sup_rel = ("ingredient", "it", "target")
    z_dict = model.encoder()
    y_true, y_score = [], []
    for pos_g, neg_g in loader:
        pos_s = model.pred(pos_g, z_dict)[sup_rel].reshape(-1).cpu().numpy()
        neg_s = model.pred(neg_g, z_dict)[sup_rel].reshape(-1).cpu().numpy()
        y_score.extend([pos_s, neg_s])
        y_true.extend([np.ones(len(pos_s), dtype=int), np.zeros(len(neg_s), dtype=int)])
    return np.concatenate(y_true), np.concatenate(y_score)


def train(args, hetero_graph, device):
    set_seed(args.seed)
    sup_rel = ("ingredient", "it", "target")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    src_all, dst_all = hetero_graph.edges(etype=sup_rel)
    all_pairs = np.column_stack((src_all.cpu().numpy(), dst_all.cpu().numpy()))
    num_src = hetero_graph.num_nodes("ingredient")
    num_dst = hetero_graph.num_nodes("target")
    known_pos_keys = np.unique(all_pairs[:, 0] * num_dst + all_pairs[:, 1])

    kf = KFold(n_splits=args.k_fold, shuffle=True, random_state=args.seed)
    fold_metrics = []

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(all_pairs), start=1):
        t0 = time.time()
        set_seed(args.seed + fold)

        # Split train_val into training and independent validation sets
        split_rng = np.random.RandomState(args.seed + fold * 101)
        perm = split_rng.permutation(train_val_idx)
        n_val = max(1, int(round(len(perm) * args.val_ratio)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

        # Sample disjoint fixed negatives for test and val, and exclude both from training
        test_neg = sample_unique_negatives(
            len(test_idx), num_src, num_dst, known_pos_keys, np.random.RandomState(args.seed + fold + 100)
        )
        test_neg_keys = test_neg[:, 0] * num_dst + test_neg[:, 1]

        val_excluded = np.union1d(known_pos_keys, test_neg_keys)
        val_neg = sample_unique_negatives(
            len(val_idx), num_src, num_dst, val_excluded, np.random.RandomState(args.seed + fold + 200)
        )
        val_neg_keys = val_neg[:, 0] * num_dst + val_neg[:, 1]

        train_excluded = np.union1d(val_excluded, val_neg_keys)

        train_g = build_train_graph(hetero_graph, train_idx)
        train_loader = PairLoader(
            train_g, all_pairs[train_idx], args.batch_size, neg_k=args.neg_k,
            excluded_keys=train_excluded, shuffle=True, seed=args.seed + fold
        )
        val_loader = PairLoader(
            train_g, all_pairs[val_idx], args.batch_size, neg_k=1, fixed_neg=val_neg, shuffle=False
        )
        test_loader = PairLoader(
            train_g, all_pairs[test_idx], args.batch_size, neg_k=1, fixed_neg=test_neg, shuffle=False
        )

        model = MCGHGT(args, train_g).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_period, gamma=args.lr_decay)

        best_val_auprc = -1.0
        best_threshold = 0.0
        best_state = None

        for epoch in range(1, args.num_epochs + 1):
            model.train()
            losses = []
            for pos_g, neg_g in train_loader:
                pos_s, neg_s = model(pos_g, neg_g)
                loss = compute_loss(pos_s, neg_s, sup_rel, tau=args.tau)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                losses.append(loss.item())
            scheduler.step()

            if epoch % args.log_every == 0:
                print(f"[Fold {fold}] epoch={epoch:03d} loss={np.mean(losses):.4f}")

            if epoch % args.val_every == 0 or epoch == args.num_epochs:
                y_val, s_val = predict(model, val_loader)
                val_auprc = float(average_precision_score(y_val, s_val))
                if val_auprc > best_val_auprc:
                    best_val_auprc = val_auprc
                    best_threshold = select_threshold(y_val, s_val)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Load best validation checkpoint and evaluate once on the held-out test set
        ckpt_path = os.path.join(args.checkpoint_dir, f"fold{fold}.pt")
        torch.save(best_state, ckpt_path)
        model.load_state_dict(best_state)
        y_test, s_test = predict(model, test_loader)
        test_metrics = compute_metrics(y_test, s_test, best_threshold)
        fold_metrics.append(test_metrics)

        print(
            f"[Fold {fold}] time={time.time() - t0:.1f}s | val_AUPRC={best_val_auprc:.4f} | "
            f"AUROC={test_metrics['auroc']:.4f} | AUPRC={test_metrics['auprc']:.4f} | "
            f"ACC={test_metrics['accuracy']:.4f} | SEN={test_metrics['sensitivity']:.4f} | "
            f"SPE={test_metrics['specificity']:.4f} | MCC={test_metrics['mcc']:.4f}"
        )

    print(f"\n=== CVS1 {args.k_fold}-Fold Summary ===")
    for k in ("auroc", "auprc", "accuracy", "sensitivity", "specificity", "f1", "mcc"):
        vals = np.array([m[k] for m in fold_metrics])
        print(f"{k.upper():12s}: {vals.mean():.4f} +/- {vals.std(ddof=1) if len(vals) > 1 else 0.0:.4f}")
