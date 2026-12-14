import os
import random
import logging
from pathlib import Path

import numpy as np
import torch
import torch.utils.data

from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from data_loader import MolecularDegradationDataset, batch_collate
from architecture import *
from trainer import run_training, evaluate_model

BATCH_SIZE = 2
NUM_EPOCHS = 100
BASE_LR = 0.0001
EXPERIMENT_NAME = "MolBind-PROTAC"
DATA_ROOT = "data"

GLOBAL_SEED = 42
torch.cuda.manual_seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)


def fix_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main():
    Path("log").mkdir(exist_ok=True)
    Path("model").mkdir(exist_ok=True)
    logging.basicConfig(filename="log/" + EXPERIMENT_NAME + ".log", level=logging.INFO)
    fix_random_seed(GLOBAL_SEED)
    # ==================== DEFINE PATHS ====================
    train_csv = 'data/train.csv'
    val_csv = 'data/val.csv'

    train_mol2_dir = 'data/mol2_files/'
    val_mol2_dir = 'data/mol2_files/'

    train_embeddings_dir = 'data/esm/'
    val_embeddings_dir = 'data/esm/'

    # ==================== CHECK EMBEDDINGS EXIST ====================
    if not os.path.exists(train_embeddings_dir):
        print("\n" + "="*80)
        print("❌ ERROR: Train embeddings directory not found!")
        print("="*80)
        print(f"Expected location: {train_embeddings_dir}")
        logging.error(f"Train embeddings directory not found: {train_embeddings_dir}")
        raise SystemExit(1)

    if not os.path.exists(val_embeddings_dir):
        print("\n" + "="*80)
        print("❌ ERROR: Validation embeddings directory not found!")
        print("="*80)
        print(f"Expected location: {val_embeddings_dir}")
        logging.error(f"Validation embeddings directory not found: {val_embeddings_dir}")
        raise SystemExit(1)

    train_embedding_files = [f for f in os.listdir(train_embeddings_dir) if f.endswith('.pt')]
    val_embedding_files = [f for f in os.listdir(val_embeddings_dir) if f.endswith('.pt')]

    print(f"\n✅ Found {len(train_embedding_files)} embedding files in {train_embeddings_dir}")
    print(f"✅ Found {len(val_embedding_files)} embedding files in {val_embeddings_dir}")

    logging.info(f"Found {len(train_embedding_files)} training embedding files")
    logging.info(f"Found {len(val_embedding_files)} validation embedding files")

    # ==================== LOAD DATASETS ====================
    print("\nLoading training dataset...")
    try:
        train_dataset = MolecularDegradationDataset(train_mol2_dir, train_csv, embeddings_dir=train_embeddings_dir)
        print(f"✅ Training dataset loaded successfully: {len(train_dataset)} samples")
        logging.info(f"Training dataset loaded successfully: {len(train_dataset)} samples")
    except Exception as e:
        print(f"\n❌ Error loading training dataset: {e}")
        logging.error(f"Error loading training dataset: {e}")
        import traceback
        logging.error(traceback.format_exc())
        raise SystemExit(1)

    print("\nLoading validation dataset...")
    try:
        val_dataset = MolecularDegradationDataset(val_mol2_dir, val_csv, embeddings_dir=val_embeddings_dir)
        print(f"✅ Validation dataset loaded successfully: {len(val_dataset)} samples")
        logging.info(f"Validation dataset loaded successfully: {len(val_dataset)} samples")
    except Exception as e:
        print(f"\n❌ Error loading validation dataset: {e}")
        logging.error(f"Error loading validation dataset: {e}")
        import traceback
        logging.error(traceback.format_exc())
        raise SystemExit(1)

    print(f"\nDataset sizes:")
    print(f"  Training: {len(train_dataset)} samples")
    print(f"  Validation: {len(val_dataset)} samples")

    logging.info(f"Training data: {len(train_dataset)}")
    logging.info(f"Validation data: {len(val_dataset)}")

    # ==================== CREATE DATALOADERS ====================
    num_workers = 0

    print(f"\nCreating data loaders...")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Num workers: {num_workers}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=batch_collate,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        collate_fn=batch_collate,
        num_workers=num_workers,
        pin_memory=False
    )

    logging.info(f"DataLoaders created with batch_size={BATCH_SIZE}, num_workers={num_workers}")
    logging.info(f"Training batches: {len(train_loader)}")
    logging.info(f"Validation batches: {len(val_loader)}")

    # ==================== INITIALIZE MODELS ====================
    print("\nInitializing models...")

    e3_protein_net = ProteinEncoder()
    target_net = ProteinEncoder()
    EMBED_DIM = 128

    warhead_net = MolecularGraphNet(num_embeddings=10, dim=EMBED_DIM)
    e3_ligand_net = MolecularGraphNet(num_embeddings=10, dim=EMBED_DIM)
    linker_net = MolecularGraphNet(num_embeddings=10, dim=EMBED_DIM)

    model = BioActivityPredictor(
        e3_ligand_net,
        e3_protein_net,
        warhead_net,
        target_net,
        linker_net,
        dim=320
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Model initialized")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    logging.info(f"Model - Total params: {total_params:,}, Trainable: {trainable_params:,}")

    # ==================== SETUP DEVICE & TENSORBOARD ====================
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    logging.info(f"Using device: {device}")

    writer = SummaryWriter(f'runs/{EXPERIMENT_NAME}')
    print(f"TensorBoard logging to: runs/{EXPERIMENT_NAME}")
    print(f"  View with: tensorboard --logdir=runs")
    logging.info(f"TensorBoard writer initialized: runs/{EXPERIMENT_NAME}")
    model = model.to(device)

    # ==================== TRAINING ====================
    print("\n" + "="*80)
    print("STARTING TRAINING")
    print("="*80)
    logging.info("="*80)
    logging.info("STARTING TRAINING")
    logging.info("="*80)

    model = run_training(
        model,
        train_loader=train_loader,
        valid_loader=val_loader,
        device=device,
        writer=writer,
        run_name=EXPERIMENT_NAME,
        batch_size=BATCH_SIZE,
        epoch=NUM_EPOCHS,
        lr=BASE_LR,
        accumulation_steps=8,
    )

    print("="*80)
    print("✅ TRAINING COMPLETE")
    print("="*80)
    logging.info("✅ TRAINING COMPLETE")

    writer.close()


if __name__ == "__main__":
    main()