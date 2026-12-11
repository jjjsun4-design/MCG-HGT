import os
import random

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def set_seed(seed=410):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)
    dgl.seed(seed)


def read_edges(path):
    df = pd.read_csv(path, sep=r"[,\s\t]+", header=None, engine="python")
    df = df.iloc[:, :2].copy()
    df.columns = ["source", "target"]
    return df.astype(int)


def load_csv_embeddings(path):
    df = pd.read_csv(path)
    ids = None
    for col in ("Node ID", "node_id"):
        if col in df.columns:
            ids = df[col].to_numpy(dtype=np.int64, copy=True)
            df = df.drop(columns=[col])
            break
    num_cols = df.select_dtypes(include=[np.number]).columns
    emb = torch.from_numpy(df[num_cols].to_numpy(dtype=np.float32, copy=True))
    return emb, ids


def process_data(args):
    edges = read_edges(os.path.join(args.data_dir, "edges.txt"))
    is_edges = read_edges(os.path.join(args.data_dir, "ingredient_similarity.txt"))
    ts_edges = read_edges(os.path.join(args.data_dir, "target_similarity.txt"))

    emb_ing, ids_ing = load_csv_embeddings(args.ligand_embed)
    emb_tgt, ids_tgt = load_csv_embeddings(args.target_embed)
    features = {
        "ingredient": emb_ing,
        "target": emb_tgt,
        "ingredient_ids": None if ids_ing is None else torch.from_numpy(ids_ing),
        "target_ids": None if ids_tgt is None else torch.from_numpy(ids_tgt),
    }
    return edges, is_edges, ts_edges, features


def build_graph(args, edges, is_edges, ts_edges, features, device):
    e = torch.from_numpy(edges.values).long()
    graph_data = {
        ("ingredient", "it", "target"): (e[:, 0], e[:, 1]),
        ("target", "ti", "ingredient"): (e[:, 1], e[:, 0]),
    }
    if args.graph_struct in (1, 3):
        is_e = torch.from_numpy(is_edges.values).long()
        graph_data[("ingredient", "is", "ingredient")] = (
            torch.cat([is_e[:, 0], is_e[:, 1]]),
            torch.cat([is_e[:, 1], is_e[:, 0]]),
        )
    if args.graph_struct in (2, 3):
        ts_e = torch.from_numpy(ts_edges.values).long()
        graph_data[("target", "ts", "target")] = (
            torch.cat([ts_e[:, 0], ts_e[:, 1]]),
            torch.cat([ts_e[:, 1], ts_e[:, 0]]),
        )

    emb_ing, emb_tgt = features["ingredient"], features["target"]
    ing_ids, tgt_ids = features["ingredient_ids"], features["target_ids"]

    num_ing = max(int(edges["source"].max()), int(is_edges.values.max())) + 1
    num_tgt = max(int(edges["target"].max()), int(ts_edges.values.max())) + 1

    g = dgl.heterograph(graph_data, num_nodes_dict={"ingredient": num_ing, "target": num_tgt}).to(device)

    feat_ing = torch.zeros((num_ing, emb_ing.shape[1]), dtype=torch.float32)
    if ing_ids is None:
        feat_ing[: emb_ing.shape[0]] = emb_ing
    else:
        feat_ing[ing_ids] = emb_ing
    g.nodes["ingredient"].data["features"] = feat_ing.to(device)

    feat_tgt = torch.zeros((num_tgt, emb_tgt.shape[1]), dtype=torch.float32)
    if tgt_ids is None:
        feat_tgt[: emb_tgt.shape[0]] = emb_tgt
    else:
        feat_tgt[tgt_ids] = emb_tgt
    g.nodes["target"].data["features"] = feat_tgt.to(device)

    return g


def compute_loss(pos_score, neg_score, etype, tau=0.07):
    pos = pos_score[etype].reshape(-1) / tau
    batch_size = pos.shape[0]
    neg = neg_score[etype].reshape(-1) / tau
    k = neg.numel() // batch_size
    logits = torch.cat([pos.unsqueeze(1), neg[: batch_size * k].view(batch_size, k)], dim=1)
    labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)
