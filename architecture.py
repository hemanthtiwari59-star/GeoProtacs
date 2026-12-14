import os
import tempfile
import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch
# The default home-directory cache can block on its lock in restricted Windows sessions.
if os.name == "nt":
    os.environ.setdefault("CACHE_PATH", os.path.join(tempfile.gettempdir(), "se3-audit-cache"))

from se3_transformer_pytorch import SE3Transformer


class ProteinEncoder(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.projection = nn.Identity()

    def forward(self, x):
        x = self.projection(x)
        return x


class MolecularGraphNet(nn.Module):
    """SE(3) Transformer block to process 3D graph data."""
    def __init__(self, num_embeddings, dim=128,
                 depth=1, heads=9, dim_head=8, num_degrees=1):
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, dim)
        self.transformer = SE3Transformer(
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            num_degrees=num_degrees
        )

    def forward(self, data):
        feats, coors, batch = data.x, data.pos, data.batch
        feats = self.embed(feats.reshape(-1))
        dense_feats, node_mask = to_dense_batch(feats, batch)
        dense_coors, _ = to_dense_batch(coors, batch)
        transformed_feats_dict = self.transformer(dense_feats, dense_coors, mask=node_mask)
        scalar_feats = transformed_feats_dict
        scalar_feats = scalar_feats.masked_fill(~node_mask[..., None], 0.)
        return scalar_feats


class BioActivityPredictor(nn.Module):
    def __init__(self,
                 e3_ligand_net,
                 e3_protein_net,
                 warhead_net,
                 target_net,
                 linker_net,
                 dim=320,
                 proj_dim=128,
                 drop_out=0.2):
        super().__init__()

        self.e3_ligand_net = e3_ligand_net
        self.e3_protein_net = e3_protein_net
        self.warhead_net = warhead_net
        self.target_net = target_net
        self.linker_net = linker_net

        self.proj = nn.Linear(dim, proj_dim)

        self.cross_attn = nn.Linear(proj_dim, proj_dim)
        self.target_gate = nn.Linear(proj_dim, proj_dim)
        self.e3_gate = nn.Linear(proj_dim, proj_dim)

        self.act = nn.LeakyReLU()
        self.gate_act = nn.Sigmoid()

        self.drop_a = nn.Dropout(drop_out)
        self.drop_b = nn.Dropout(drop_out)
        self.drop_c = nn.Dropout(drop_out)

        self.dense1 = nn.Linear(proj_dim * 2, 512)
        self.dense2 = nn.Linear(512, 256)
        self.dense3 = nn.Linear(256, 128)

        self.classifier = nn.Linear(128, 2)

    def forward(self,
                e3_ligand,
                e3_protein,
                warhead,
                target,
                linker):

        target = self.proj(target)
        e3_protein = self.proj(e3_protein)

        v_0 = self.e3_ligand_net(e3_ligand)
        v_1 = self.warhead_net(warhead)
        v_2 = self.linker_net(linker)
        v_t = self.target_net(target)
        v_l = self.e3_protein_net(e3_protein)

        v_d = torch.cat([v_1, v_2, v_0], dim=1)
        v_t_d = torch.cat([v_t, v_d], dim=1)
        v_l_d = torch.cat([v_l, v_d], dim=1)

        target_gate = self.target_gate(v_t_d)
        e3_gate = self.e3_gate(v_l_d)

        t_gate_layers = target_gate.unsqueeze(2).repeat(1, 1, v_l_d.shape[-2], 1)
        l_gate_layers = e3_gate.unsqueeze(1).repeat(1, v_t_d.shape[-2], 1, 1)

        attn_matrix = self.cross_attn(self.act(t_gate_layers + l_gate_layers))

        target_weights = self.gate_act(attn_matrix.mean(2))
        e3_weights = self.gate_act(attn_matrix.mean(1))

        v_t_d = v_t_d * 0.5 + v_t_d * target_weights
        v_l_d = v_l_d * 0.5 + v_l_d * e3_weights

        h1 = self.act(self.dense1(
            torch.cat([torch.sum(v_t_d, 1), torch.sum(v_l_d, 1)], dim=1)
        ))

        h1 = self.drop_b(h1)
        h2 = self.act(self.dense2(h1))
        h2 = self.drop_c(h2)
        h3 = self.act(self.dense3(h2))

        output = self.classifier(h3)

        return output, target_weights, e3_weights