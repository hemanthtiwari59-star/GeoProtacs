import torch
import pandas as pd
import os
from tqdm import tqdm
from helpers import SequenceEmbedder, embedding_filename


def generate_protein_embeddings(csv_file, output_dir, device=None):
    """
    Precompute protein sequence embeddings for all entries in the dataset.

    Args:
        csv_file: Path to the CSV file containing the data
        output_dir: Directory to save the precomputed embeddings
        device: Device to run the embedding model on ('cuda' or 'cpu')
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_file)
    print(f"Loaded {len(df)} samples from {csv_file}")

    print(f"Initializing sequence embedder on {device}...")
    embedder = SequenceEmbedder(device=device)

    sequences = pd.concat([df["target_sequence"], df["e3_ligase_sequence"]]).unique()
    for sequence in tqdm(sequences, desc="Embedding unique sequences"):
        path = os.path.join(output_dir, embedding_filename(sequence))
        torch.save(embedder.embed_sequence(sequence).cpu(), path)
    print(f"Saved {len(sequences)} unique embeddings to {output_dir}")


if __name__ == "__main__":
    CSV_FILE = 'data/1979_samples.csv'
    OUTPUT_DIR = 'data/esm/'
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    generate_protein_embeddings(CSV_FILE, OUTPUT_DIR, DEVICE)