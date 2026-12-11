import argparse
import math
import warnings
import torch

from data import build_graph, process_data
from train import train

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="MCG-HGT")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--ligand_embed", type=str, default="data/ingredients_embeddings.csv")
    parser.add_argument("--target_embed", type=str, default="data/protein_embeddings.csv")
    parser.add_argument("--graph_struct", type=int, default=3)

    parser.add_argument("--in_dim", type=int, default=512)
    parser.add_argument("--h_dim", type=int, default=2048)
    parser.add_argument("--out_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--hgt_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--gate_bias", type=float, default=1.0)
    parser.add_argument("--sem_hidden", type=int, default=64)
    parser.add_argument("--sem_gate_bias", type=float, default=0.8)

    parser.add_argument("--k_fold", type=int, default=10)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--neg_k", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--lr_period", type=int, default=30)
    parser.add_argument("--lr_decay", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    return parser.parse_args()


def validate_args(args):
    if args.graph_struct not in (0, 1, 2, 3):
        raise ValueError("graph_struct must be 0, 1, 2, or 3")
    if args.in_dim < 1 or args.h_dim < 1 or args.out_dim < 1 or args.sem_hidden < 1:
        raise ValueError("model dimensions must be >= 1")
    if args.num_layers < 1 or args.hgt_heads < 1:
        raise ValueError("num_layers and hgt_heads must be >= 1")
    if (args.num_layers > 1 and args.h_dim % args.hgt_heads != 0) or args.out_dim % args.hgt_heads != 0:
        raise ValueError("h_dim and out_dim must be divisible by hgt_heads")
    if not math.isfinite(args.dropout) or not (0.0 <= args.dropout < 1.0):
        raise ValueError("dropout must be in [0, 1)")
    if not math.isfinite(args.gate_bias) or not math.isfinite(args.sem_gate_bias):
        raise ValueError("gate bias must be finite")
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


def main():
    args = parse_args()
    validate_args(args)
    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    edges, is_edges, ts_edges, features = process_data(args)
    hetero_graph = build_graph(args, edges, is_edges, ts_edges, features, device)
    train(args, hetero_graph, features, device)


if __name__ == "__main__":
    main()
