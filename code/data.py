import math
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


def _to_int_array(series, label="node id"):
    vals = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(vals).all() or not np.all(vals == np.floor(vals)):
        raise ValueError(f"non-integer {label}")
    return vals.astype(np.int64)


def read_edges(path):
    df = pd.read_csv(path, sep=r"[,\s\t]+", header=None, engine="python")
    df = df.iloc[:, :2].copy()
    df.columns = ["source", "target"]
    src = _to_int_array(df["source"], "edge source")
    dst = _to_int_array(df["target"], "edge target")
    if len(src) > 0 and (src.min() < 0 or dst.min() < 0):
        raise ValueError("negative node id in edges")
    return pd.DataFrame({"source": src, "target": dst})


def _unique_undirected_edges(df):
    u = df["source"].to_numpy(dtype=np.int64)
    v = df["target"].to_numpy(dtype=np.int64)
    keep = u != v
    u, v = u[keep], v[keep]
    pairs = np.vstack([np.column_stack((u, v)), np.column_stack((v, u))])
    pairs = np.unique(pairs, axis=0)
    return torch.from_numpy(pairs[:, 0]).long(), torch.from_numpy(pairs[:, 1]).long()


def load_entity_info(data_dir):
    ing_smiles = {}
    tgt_seq = {}
    ing_id_to_node = {}
    tgt_id_to_node = {}

    ing_xlsx = os.path.join(data_dir, "1237ingredients.xlsx")
    if os.path.isfile(ing_xlsx):
        df = pd.read_excel(ing_xlsx)
        if {"Node ID", "Smiles"}.issubset(df.columns):
            ing_smiles = dict(zip(df["Node ID"].astype(int), df["Smiles"].astype(str).str.strip()))
        if {"Node ID", "Compound ID"}.issubset(df.columns):
            ing_id_to_node = dict(zip(df["Compound ID"].astype(str).str.strip(), df["Node ID"].astype(int)))

    tgt_xlsx = os.path.join(data_dir, "2204Targets.xlsx")
    if os.path.isfile(tgt_xlsx):
        df = pd.read_excel(tgt_xlsx)
        if {"Node ID", "Sequence"}.issubset(df.columns):
            tgt_seq = dict(zip(df["Node ID"].astype(int), df["Sequence"].astype(str).str.strip()))
        if {"Node ID", "Target ID"}.issubset(df.columns):
            tgt_id_to_node = dict(zip(df["Target ID"].astype(str).str.strip(), df["Node ID"].astype(int)))

    return ing_smiles, tgt_seq, ing_id_to_node, tgt_id_to_node


def load_csv_embeddings(path, str_id_map=None):
    df = pd.read_csv(path)
    ids = None

    for col in ("Node ID", "node_id"):
        if col in df.columns:
            raw_ids = df[col]
            if raw_ids.isna().any():
                raise ValueError(f"missing {col}")
            ids = _to_int_array(raw_ids, col)
            df = df.drop(columns=[col])
            break

    if ids is None and str_id_map:
        for col in ("Compound ID", "compound_id", "Ingredient ID", "ingredient_id", "Target ID", "target_id", "Unnamed: 0"):
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                keys = df[col].astype(str).str.strip().tolist()
                if any(k not in str_id_map for k in keys):
                    raise ValueError(f"unknown id in {col}")
                ids = np.array([str_id_map[k] for k in keys], dtype=np.int64)
                df = df.drop(columns=[col])
                break

    if ids is not None and len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate node ids")

    if df.shape[1] == 0:
        raise ValueError("no feature columns")
    if df.shape[0] == 0:
        raise ValueError("empty feature table")
    feat_cols = [pd.to_numeric(df[col], errors="raise").to_numpy(dtype=np.float32, copy=True) for col in df.columns]
    emb = torch.from_numpy(np.column_stack(feat_cols))
    if not torch.isfinite(emb).all():
        raise ValueError("non-finite feature values")
    return emb, ids


def _align_features(emb, ids, num_nodes, name="node"):
    if not torch.isfinite(emb).all():
        raise ValueError("non-finite feature values")
    if ids is None:
        if emb.shape[0] != num_nodes:
            raise ValueError("feature row count mismatch")
        return emb.clone()

    if len(ids) > 0 and (int(ids.min().item()) < 0 or int(ids.max().item()) >= num_nodes):
        raise ValueError("node id out of range")
    missing = num_nodes - len(ids)
    if missing > 0:
        print(f"warning: {missing} {name} nodes missing features, zero-filled")
    aligned = torch.zeros((num_nodes, emb.shape[1]), dtype=torch.float32)
    aligned[ids] = emb
    return aligned


def process_data(args):
    edges = read_edges(os.path.join(args.data_dir, "edges.txt"))
    is_edges = read_edges(os.path.join(args.data_dir, "ingredient_similarity.txt"))
    ts_edges = read_edges(os.path.join(args.data_dir, "target_similarity.txt"))

    ing_smiles, tgt_seq, ing_id_to_node, tgt_id_to_node = load_entity_info(args.data_dir)
    emb_ing, ids_ing = load_csv_embeddings(args.ligand_embed, str_id_map=ing_id_to_node)
    emb_tgt, ids_tgt = load_csv_embeddings(args.target_embed, str_id_map=tgt_id_to_node)

    features = {
        "ingredient": emb_ing,
        "target": emb_tgt,
        "ingredient_ids": None if ids_ing is None else torch.from_numpy(ids_ing),
        "target_ids": None if ids_tgt is None else torch.from_numpy(ids_tgt),
        "ing_smiles": ing_smiles,
        "tgt_seq": tgt_seq,
    }
    return edges, is_edges, ts_edges, features


def build_graph(args, edges, is_edges, ts_edges, features, device):
    if args.graph_struct not in (0, 1, 2, 3):
        raise ValueError("graph_struct must be 0, 1, 2, or 3")
    e = torch.from_numpy(edges.values).long()
    graph_data = {
        ("ingredient", "it", "target"): (e[:, 0], e[:, 1]),
        ("target", "ti", "ingredient"): (e[:, 1], e[:, 0]),
    }
    if args.graph_struct in (1, 3):
        graph_data[("ingredient", "is", "ingredient")] = _unique_undirected_edges(is_edges)
    if args.graph_struct in (2, 3):
        graph_data[("target", "ts", "target")] = _unique_undirected_edges(ts_edges)

    ing_smiles = features.get("ing_smiles", {})
    tgt_seq = features.get("tgt_seq", {})
    num_ing = max(int(edges["source"].max()), int(is_edges.values.max()), max(ing_smiles, default=-1)) + 1
    num_tgt = max(int(edges["target"].max()), int(ts_edges.values.max()), max(tgt_seq, default=-1)) + 1

    g = dgl.heterograph(graph_data, num_nodes_dict={"ingredient": num_ing, "target": num_tgt}).to(device)
    g.nodes["ingredient"].data["features"] = _align_features(
        features["ingredient"], features["ingredient_ids"], num_ing, "ingredient"
    ).to(device)
    g.nodes["target"].data["features"] = _align_features(
        features["target"], features["target_ids"], num_tgt, "target"
    ).to(device)
    return g


def compute_loss(pos_score, neg_score, etype, tau=0.07):
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and > 0")
    pos = pos_score[etype].reshape(-1) / tau
    batch_size = pos.shape[0]
    neg = neg_score[etype].reshape(-1) / tau
    k = neg.numel() // batch_size
    logits = torch.cat([pos.unsqueeze(1), neg[: batch_size * k].view(batch_size, k)], dim=1)
    labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)
