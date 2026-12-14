import torch
import pandas as pd
import os
import numpy as np
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.utils import to_scipy_sparse_matrix
from torch_geometric.data import Data, Batch
from helpers import SequenceEmbedder, embedding_filename


MOLECULE_ATOM_TYPES = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']
AMINO_ACID_MAP = {"A": 1, "C": 2, "B": 3, "E": 4, "D": 5, "G": 6,
                  "F": 7, "I": 8, "H": 9, "K": 10, "M": 11, "L": 12,
                  "O": 13, "N": 14, "Q": 15, "P": 16, "S": 17, "R": 18,
                  "U": 19, "T": 20, "W": 21, "V": 22, "Y": 23, "X": 24, "Z": 25}
BOND_TYPE_MAP = {'1': 1, '2': 2, '3': 3, 'ar': 4, 'am': 5}


def encode_sequence(line, char_map, MAX_SEQ_LEN=1000):
    X = np.zeros(MAX_SEQ_LEN, np.int64())
    for i, ch in enumerate(line[:MAX_SEQ_LEN]):
        X[i] = char_map[ch]
    return X


def parse_mol2_to_graph(path, atom_types):
    with open(path) as f:
        lines = f.readlines()
    try:
        atom_end_line = lines.index('@<TRIPOS>UNITY_ATOM_ATTR\n')
    except ValueError:
        atom_end_line = lines.index('@<TRIPOS>BOND\n')

    atom_lines = lines[lines.index('@<TRIPOS>ATOM\n') + 1:atom_end_line]
    bond_lines = lines[lines.index('@<TRIPOS>BOND\n') + 1:]
    atoms = []
    positions = []
    for atom in atom_lines:
        ele = atom.split()[5].split('.')[0]
        atoms.append(atom_types.index(ele)
                     if ele in atom_types
                     else len(atom_types))
        positions.append([float(atom.split()[2]), float(atom.split()[3]), float(atom.split()[4])])
    edge_1 = [int(i.split()[1]) - 1 for i in bond_lines]
    edge_2 = [int(i.split()[2]) - 1 for i in bond_lines]
    edge_attr = [BOND_TYPE_MAP[i.split()[3]] for i in bond_lines]
    x = torch.tensor(atoms)
    edge_idx = torch.tensor([edge_1 + edge_2, edge_2 + edge_1], dtype=torch.long)
    edge_attr = torch.tensor(edge_attr + edge_attr)

    positions = torch.tensor(positions)
    sparse_edge = to_scipy_sparse_matrix(edge_idx, edge_attr, num_nodes=len(atoms)).todense()
    sparse_edge = torch.from_numpy(np.array(sparse_edge, dtype=np.float32).flatten())
    graph = Data(x=x, pos=positions, edge=sparse_edge)

    return graph


class MolecularDegradationDataset(Dataset):
    def __init__(self, data_dir, clean_data, geometric=False, sequence=False, *, embeddings_dir=None):
        self.data_dir = data_dir
        self.data = pd.read_csv(clean_data)
        self.geometric = geometric
        self.sequence = sequence
        self.embeddings_dir = embeddings_dir
        self.seq_embedder = None
        if embeddings_dir is None:
            self.seq_embedder = SequenceEmbedder(device='cuda' if torch.cuda.is_available() else 'cpu')

    def _embedding(self, sequence):
        if self.embeddings_dir is None:
            return self.seq_embedder.embed_sequence(sequence)
        path = os.path.join(self.embeddings_dir, embedding_filename(sequence))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing {path}. Run precompute_embeddings.py first.")
        return torch.load(path, map_location="cpu", weights_only=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        compound_id, target_seq, e3_seq, label = (row['compound id'], row['target_sequence'],
                                                   row['e3_ligase_sequence'], row['label'])

        self.label = int(label)

        warhead_file = os.path.join(self.data_dir, f"warhead_{compound_id}.mol2")
        e3_ligand_file = os.path.join(self.data_dir, f"e3_ligand_{compound_id}.mol2")
        linker_file = os.path.join(self.data_dir, f"linker_{compound_id}.mol2")

        warhead = parse_mol2_to_graph(warhead_file, MOLECULE_ATOM_TYPES)
        e3_ligand = parse_mol2_to_graph(e3_ligand_file, MOLECULE_ATOM_TYPES)
        linker = parse_mol2_to_graph(linker_file, MOLECULE_ATOM_TYPES)

        target_emb = self._embedding(target_seq)
        e3_emb = self._embedding(e3_seq)

        sample = {
            "ligase_ligand": e3_ligand,
            "ligase": e3_emb,
            "target_ligand": warhead,
            "target": target_emb,
            "linker": linker,
            "label": int(label),
        }
        return sample


def batch_collate(data_list):
    batch = {}
    ligase_ligand = [x["ligase_ligand"] for x in data_list]
    ligase = [x["ligase"] for x in data_list]
    target_ligand = [x["target_ligand"] for x in data_list]
    target = [x["target"] for x in data_list]
    linker = [x["linker"] for x in data_list]
    label = [x["label"] for x in data_list]

    batch["ligase_ligand"] = Batch.from_data_list(ligase_ligand)
    batch["ligase"] = pad_sequence(ligase, batch_first=True)
    batch["target_ligand"] = Batch.from_data_list(target_ligand)
    batch["target"] = pad_sequence(target, batch_first=True)
    batch["linker"] = Batch.from_data_list(linker)
    batch["label"] = torch.tensor(label)
    return batch