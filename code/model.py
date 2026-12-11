import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn.pytorch.conv import HGTConv


def _etype_key(etype):
    return f"{etype[0]}__{etype[1]}__{etype[2]}"


class GMUScore(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj_u = nn.Linear(dim, dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)
        hidden = max(32, dim // 4)
        self.gate = nn.Sequential(
            nn.Linear(2 * dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, hu, hv):
        g = self.gate(torch.cat([hu, hv], dim=-1)).squeeze(-1)
        s = (self.proj_u(hu) * self.proj_v(hv)).sum(dim=-1)
        return g * s


class HGTEncoder(nn.Module):
    def __init__(self, g_hetero, in_dim=512, hid_dim=2048, out_dim=512, num_layers=3, heads=8, dropout=0.2, gate_bias=1.0):
        super().__init__()
        self.g_hetero = g_hetero
        self.g_homo = dgl.to_homogeneous(g_hetero).to(g_hetero.device)
        self.ntype = self.g_homo.ndata[dgl.NTYPE]
        self.nid = self.g_homo.ndata[dgl.NID]
        self.etype = self.g_homo.edata[dgl.ETYPE]

        self.ntypes = list(g_hetero.ntypes)
        self.ntype_to_id = {nt: i for i, nt in enumerate(self.ntypes)}
        self.num_nodes_by_type = {nt: g_hetero.num_nodes(nt) for nt in self.ntypes}
        self.in_dim = in_dim
        self.dropout = nn.Dropout(dropout)

        self.input_proj = nn.ModuleDict()
        for nt in self.ntypes:
            d_raw = g_hetero.nodes[nt].data["features"].shape[1]
            self.input_proj[nt] = nn.Sequential(
                nn.Linear(d_raw, 2 * in_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(2 * in_dim, in_dim),
                nn.LayerNorm(in_dim),
            )

        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if heads < 1:
            raise ValueError("heads must be >= 1")
        if num_layers == 1:
            layer_dims = [(in_dim, out_dim)]
        else:
            layer_dims = [(in_dim, hid_dim)] + [(hid_dim, hid_dim)] * (num_layers - 2) + [(hid_dim, out_dim)]

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_proj = nn.ModuleList()
        self.res_gate = nn.ModuleList()

        num_ntypes = len(g_hetero.ntypes)
        num_etypes = len(g_hetero.canonical_etypes)
        for d_in, d_out in layer_dims:
            if d_out % heads != 0:
                raise ValueError(f"dim {d_out} must be divisible by heads {heads}")
            self.layers.append(
                HGTConv(d_in, d_out // heads, heads, num_ntypes=num_ntypes, num_etypes=num_etypes, dropout=dropout, use_norm=True)
            )
            self.norms.append(nn.LayerNorm(d_out))
            self.res_proj.append(nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity())
            self.res_gate.append(nn.Linear(d_out, d_out))

        with torch.no_grad():
            for gate in self.res_gate:
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, gate_bias)

    def forward(self):
        device = self.g_homo.device
        h = torch.zeros(self.g_homo.num_nodes(), self.in_dim, device=device)
        for nt in self.ntypes:
            mask = self.ntype == self.ntype_to_id[nt]
            raw = self.g_hetero.nodes[nt].data["features"]
            proj = self.input_proj[nt](raw)
            h[mask] = proj[self.nid[mask].long()]

        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            y = layer(self.g_homo, h, self.ntype, self.etype, presorted=True)
            x = self.res_proj[i](h)
            g = torch.sigmoid(self.res_gate[i](y))
            y = g * y + (1.0 - g) * x
            h = self.dropout(F.gelu(norm(y)))

        z_dict = {}
        for nt in self.ntypes:
            mask = self.ntype == self.ntype_to_id[nt]
            h_t = h[mask]
            out = torch.zeros(self.num_nodes_by_type[nt], h_t.size(-1), device=device, dtype=h_t.dtype)
            out[self.nid[mask].long()] = h_t
            z_dict[nt] = out
        return z_dict


class ScorePredictor(nn.Module):
    def __init__(self, out_dim, score_etypes=(("ingredient", "it", "target"),), sem_hidden=64, sem_gate_bias=0.8):
        super().__init__()
        self.scorer = GMUScore(out_dim)
        self.rel_gate = nn.ModuleDict()
        for et in score_etypes:
            mlp = nn.Sequential(
                nn.Linear(2 * out_dim, sem_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(sem_hidden, 1),
                nn.Sigmoid(),
            )
            with torch.no_grad():
                nn.init.zeros_(mlp[2].weight)
                nn.init.constant_(mlp[2].bias, sem_gate_bias)
            self.rel_gate[_etype_key(et)] = mlp

    def forward(self, pair_graph, h_dict):
        with pair_graph.local_scope():
            for nt, h_full in h_dict.items():
                pair_graph.nodes[nt].data["h"] = h_full

            scores = {}
            for et in pair_graph.canonical_etypes:
                key = _etype_key(et)

                def _score_edges(edges, etype_key=key):
                    hu, hv = edges.src["h"], edges.dst["h"]
                    s = self.scorer(hu, hv)
                    g_sem = self.rel_gate[etype_key](torch.cat([hu, hv], dim=-1)).squeeze(-1)
                    return {"score": g_sem * s}

                pair_graph.apply_edges(_score_edges, etype=et)
                scores[et] = pair_graph.edges[et].data["score"]
            return scores


class MCGHGT(nn.Module):
    def __init__(self, args, g_hetero):
        super().__init__()
        self.encoder = HGTEncoder(
            g_hetero,
            in_dim=args.in_dim,
            hid_dim=args.h_dim,
            out_dim=args.out_dim,
            num_layers=args.num_layers,
            heads=args.hgt_heads,
            dropout=args.dropout,
            gate_bias=args.gate_bias,
        )
        self.pred = ScorePredictor(
            out_dim=args.out_dim,
            sem_hidden=args.sem_hidden,
            sem_gate_bias=args.sem_gate_bias,
        )

    def forward(self, pos_graph, neg_graph):
        z_dict = self.encoder()
        return self.pred(pos_graph, z_dict), self.pred(neg_graph, z_dict)
