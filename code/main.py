import argparse
import warnings
import torch

from data import build_graph, process_data
from train import train

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="MCG-HGT training script (CVS1).")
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
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--neg_k", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--lr_period", type=int, default=30)
    parser.add_argument("--lr_decay", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--val_every", type=int, default=3)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    edges, is_edges, ts_edges, features = process_data(args)
    hetero_graph = build_graph(args, edges, is_edges, ts_edges, features, device)
    train(args, hetero_graph, device)


if __name__ == "__main__":
    main()
