import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import to_scipy_sparse_matrix
import argparse
from architecture import *
from helpers import *
from pathlib import Path

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
CHECKPOINT_PATH = "model/MolBind-PROTAC.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MOLECULE_ATOM_TYPES = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P']
BOND_TYPE_MAP = {'1': 1, '2': 2, '3': 3, 'ar': 4, 'am': 5}

# ------------------------------------------------------------------
# SMILES → Graph
# ------------------------------------------------------------------
def smiles_to_graph(smiles, atom_types):
    mol2_str = convert_smiles_to_mol2(smiles)
    lines = mol2_str.splitlines(keepends=True)

    try:
        atom_end_line = lines.index('@<TRIPOS>UNITY_ATOM_ATTR\n')
    except ValueError:
        atom_end_line = lines.index('@<TRIPOS>BOND\n')

    atom_lines = lines[lines.index('@<TRIPOS>ATOM\n') + 1:atom_end_line]
    bond_lines = lines[lines.index('@<TRIPOS>BOND\n') + 1:]

    atoms, positions = [], []
    for atom in atom_lines:
        parts = atom.split()
        ele = parts[5].split('.')[0]
        atoms.append(atom_types.index(ele) if ele in atom_types else len(atom_types))
        positions.append([float(parts[2]), float(parts[3]), float(parts[4])])

    edge_1 = [int(i.split()[1]) - 1 for i in bond_lines]
    edge_2 = [int(i.split()[2]) - 1 for i in bond_lines]
    edge_attr = [BOND_TYPE_MAP[i.split()[3]] for i in bond_lines]

    x = torch.tensor(atoms, dtype=torch.long)
    pos = torch.tensor(positions, dtype=torch.float)
    edge_idx = torch.tensor([edge_1 + edge_2, edge_2 + edge_1], dtype=torch.long)
    edge_attr = torch.tensor(edge_attr + edge_attr, dtype=torch.long)

    sparse_edge = to_scipy_sparse_matrix(edge_idx, edge_attr, num_nodes=len(atoms)).todense()
    sparse_edge = torch.from_numpy(np.array(sparse_edge, dtype=np.float32).flatten())

    return Data(x=x, pos=pos, edge=sparse_edge)


# ------------------------------------------------------------------
# Load model
# ------------------------------------------------------------------
def build_and_load_model(checkpoint_path=None):
    path = Path(checkpoint_path or CHECKPOINT_PATH)
    if checkpoint_path is None and not path.is_file():
        path = path.with_name(path.stem + "_best.pt")
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}. Supply trained weights with --checkpoint.")
    warhead_net = MolecularGraphNet(num_embeddings=10)
    e3_ligand_net = MolecularGraphNet(num_embeddings=10)
    linker_net = MolecularGraphNet(num_embeddings=10)

    e3_protein_net = ProteinEncoder()
    target_net = ProteinEncoder()

    model = BioActivityPredictor(
        e3_ligand_net=e3_ligand_net,
        e3_protein_net=e3_protein_net,
        warhead_net=warhead_net,
        target_net=target_net,
        linker_net=linker_net,
    )

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


# ------------------------------------------------------------------
# Read input files
# ------------------------------------------------------------------
def load_fasta(file_path):
    with open(file_path, "r") as f:
        lines = f.readlines()
    return "".join([l.strip() for l in lines if not l.startswith(">")])


def load_smiles(file_path):
    with open(file_path, "r") as f:
        return f.readline().strip()


# ------------------------------------------------------------------
# Single sample prediction
# ------------------------------------------------------------------
def run_single_prediction(model, e3_smi, e3_seq, target_smi, target_seq, linker_smi, embedder):
    e3_ligand_graph = smiles_to_graph(e3_smi, MOLECULE_ATOM_TYPES)
    warhead_graph = smiles_to_graph(target_smi, MOLECULE_ATOM_TYPES)
    linker_graph = smiles_to_graph(linker_smi, MOLECULE_ATOM_TYPES)

    e3_emb = embedder.embed_sequence(e3_seq)
    target_emb = embedder.embed_sequence(target_seq)

    with torch.no_grad():
        logits, _, _ = model(
            e3_ligand_graph.to(DEVICE),
            e3_emb.unsqueeze(0).to(DEVICE),
            warhead_graph.to(DEVICE),
            target_emb.unsqueeze(0).to(DEVICE),
            linker_graph.to(DEVICE),
        )

        probs = torch.softmax(logits, dim=1)
        score = probs[:, 1].item()
        pred = torch.argmax(probs, dim=1).item()

    return pred, score


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ligase_smi", type=str, required=True)
    parser.add_argument("--ligase_fa",  type=str, required=True)
    parser.add_argument("--target_smi", type=str, required=True)
    parser.add_argument("--target_fa",  type=str, required=True)
    parser.add_argument("--linker_smi", type=str, required=True)
    parser.add_argument("--checkpoint", help="Path to a trained checkpoint")
    args = parser.parse_args()

    e3_smi = load_smiles(args.ligase_smi)
    e3_seq = load_fasta(args.ligase_fa)
    target_smi = load_smiles(args.target_smi)
    target_seq = load_fasta(args.target_fa)
    linker_smi = load_smiles(args.linker_smi)

    print("Loading model...")
    model = build_and_load_model(args.checkpoint)

    print("Loading sequence embedder...")
    embedder = SequenceEmbedder(device=str(DEVICE))

    print("Running prediction...")
    pred, score = run_single_prediction(
        model, e3_smi, e3_seq,
        target_smi, target_seq, linker_smi, embedder
    )

    print("\n================ PREDICTION RESULT ================")
    print(f"Degradation Score : {score:.4f}")
    print(f"Prediction        : {'Good Degrader' if pred == 1 else 'Bad Degrader'} ({pred})")
    print("====================================================")


if __name__ == "__main__":
    main()