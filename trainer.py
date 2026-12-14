from copy import deepcopy
import logging
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, matthews_corrcoef)
import datetime
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm


def evaluate_model(model, data_loader, device):
    """Evaluate model on a given data loader and return metrics."""
    with torch.no_grad():
        criterion = nn.CrossEntropyLoss()
        model.eval()
        y_true, y_pred, y_score = [], [], []
        total_loss, total_samples = 0.0, 0

        for batch in tqdm(data_loader, desc="Evaluating", leave=False):
            y = batch['label'].to(device)
            batch_size = y.size(0)
            outputs, _, _ = model(
                batch['ligase_ligand'].to(device),
                batch['ligase'].to(device),
                batch['target_ligand'].to(device),
                batch['target'].to(device),
                batch['linker'].to(device)
            )

            loss = criterion(outputs, y)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            probs = torch.nn.functional.softmax(outputs, 1)
            y_score.extend(probs[:, 1].cpu().tolist())
            y_pred.extend(torch.max(outputs, 1)[1].cpu().tolist())
            y_true.extend(y.cpu().tolist())

        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        accuracy = accuracy_score(y_true, y_pred)
        auroc = roc_auc_score(y_true, y_score)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        aupr = average_precision_score(y_true, y_score)
        mcc = matthews_corrcoef(y_true, y_pred)

        model.train()
        return avg_loss, accuracy, auroc, precision, recall, aupr, mcc


def run_training(model, lr=0.0001, epoch=100, train_loader=None, valid_loader=None,
                 device=None, writer=None, run_name=None, batch_size=None,
                 accumulation_steps=8, patience=10, min_lr=1e-5):

    model = model.to(device)
    best_model_params = None
    best_val_auroc = float('-inf')
    best_epoch = 0
    epochs_no_improve = 0
    early_stop = False

    class_weights = torch.Tensor([0.8158508, 1.29151292]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5,
                                  min_lr=min_lr)

    val_loss, val_acc, auroc, precision, recall, aupr, mcc = evaluate_model(model, valid_loader, device)
    logging.info(f'Initial Validation - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, '
                 f'AUROC: {auroc:.4f}, Precision: {precision:.4f}, '
                 f'Recall: {recall:.4f}, AUPR: {aupr:.4f}')

    for epo in range(epoch):
        if early_stop:
            logging.info(f'Early stopping triggered at epoch {epo}')
            break

        model.train()
        running_loss, total_num = 0.0, 0
        optimizer.zero_grad()

        train_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epo+1}/{epoch}")

        for i, batch in train_bar:
            outputs, _, _ = model(
                batch['ligase_ligand'].to(device),
                batch['ligase'].to(device),
                batch['target_ligand'].to(device),
                batch['target'].to(device),
                batch['linker'].to(device)
            )

            y = batch['label'].to(device)
            current_batch_size = y.size(0)

            loss = criterion(outputs, y)
            window_start = (i // accumulation_steps) * accumulation_steps
            window_size = min(accumulation_steps, len(train_loader) - window_start)
            loss = loss / window_size
            loss.backward()

            running_loss += loss.item() * window_size * current_batch_size
            total_num += current_batch_size

            if (i + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            train_bar.set_postfix({"loss": f"{(running_loss / total_num):.4f}"})

        if (i + 1) % accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = running_loss / total_num if total_num > 0 else 0

        val_loss, val_acc, auroc, precision, recall, aupr, mcc = evaluate_model(model, valid_loader, device)
        scheduler.step(auroc)

        if writer:
            writer.add_scalar(f"{run_name}/train_loss", avg_loss, epo)
            writer.add_scalar(f"{run_name}/val_loss", val_loss, epo)
            writer.add_scalar(f"{run_name}/val_acc", val_acc, epo)
            writer.add_scalar(f"{run_name}/auroc", auroc, epo)
            writer.add_scalar(f"{run_name}/precision", precision, epo)
            writer.add_scalar(f"{run_name}/recall", recall, epo)
            writer.add_scalar(f"{run_name}/AUPR", aupr, epo)
            writer.add_scalar(f"{run_name}/MCC", mcc, epo)
            writer.add_scalar(f"{run_name}/learning_rate", optimizer.param_groups[0]['lr'], epo)

        logging.info(f'Epoch {epo:3d} | Train Loss: {avg_loss:.4f} | '
                     f'Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | '
                     f'AUROC: {auroc:.4f} | Precision: {precision:.4f} | '
                     f'Recall: {recall:.4f} | AUPR: {aupr:.4f} | '
                     f'MCC: {mcc:.4f}'
                     f'LR: {optimizer.param_groups[0]["lr"]:.2e}')

        if auroc > best_val_auroc:
            best_val_auroc = float(auroc)
            best_model_params = deepcopy(model.state_dict())
            best_epoch = epo
            epochs_no_improve = 0
            torch.save({
                'model_state_dict': best_model_params,
                'epoch': best_epoch,
                'val_auroc': best_val_auroc,
                'optimizer_state_dict': optimizer.state_dict()
            }, f"model/{run_name}_best.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                early_stop = True

    torch.save({
        'epoch': best_epoch,
        'model_state_dict': best_model_params,
        'val_auroc': best_val_auroc,
    }, f"model/{run_name}_final.pt")

    logging.info(f'Training complete. Best AUROC: {best_val_auroc:.4f} at epoch {best_epoch}')
    model.load_state_dict(best_model_params)

    return model