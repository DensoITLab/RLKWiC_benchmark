import os
import json
import numpy as np
import math
import pandas as pd

from dataloader.dataloader import SessionDataset, collate_fn
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from model.event_embedding_model import EventEmbeddingModel
from model.relevance_estimation_model import EntityRelevanceEstimator

import utils

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tqdm import tqdm


def train_model(models, dataloader, optimizers, criterion):
    models['emb'].train()
    models['dbenc'].train()
    total_loss = 0
    effective_batch = 0
    for batch in tqdm(dataloader, desc="Training"):
        optimizers['emb'].zero_grad()
        optimizers['dbenc'].zero_grad()
        
        x, _, _ = batch
        emb = models['emb'](x)
        output = models['dbenc'](x,emb)
        if output['logits'].numel() > 0:
            loss = criterion(output['logits'], output['true'].float())
            loss.backward()
            optimizers['emb'].step()
            optimizers['dbenc'].step()
            total_loss += loss.item()
            effective_batch += 1
    
    return total_loss / effective_batch

def evaluate_model(models, dataloader, binarize, thres = 0.5):
    models['emb'].eval()
    models['dbenc'].eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            x, _, _ = batch
            emb = models['emb'](x)
            output = models['dbenc'](x,emb)
            if output['logits'].numel() > 0:
                prob = torch.sigmoid(output['logits'])
                if binarize > 0:
                    preds = (prob > thres).squeeze(dim=1).long()
                    ref = output['true'].squeeze(dim=1)
                else:
                    preds = prob.gt(thres).sum(dim=1)
                    ref = output['true'].gt(thres).sum(dim=1)
                
                all_preds.append(preds.cpu().numpy())
                all_labels.append(ref.cpu().long().numpy())
        
    return np.concatenate(all_labels,axis=0), np.concatenate(all_preds,axis=0)

def online_train_and_evaluate(models, dataloader, optimizers, criterion, binarize, thres = 0.5):
    models['emb'].train()
    models['dbenc'].train()

    scheduler = {}
    scheduler['emb'] = torch.optim.lr_scheduler.StepLR(optimizers['emb'], step_size=50, gamma=0.7)
    scheduler['dbenc'] = torch.optim.lr_scheduler.StepLR(optimizers['dbenc'], step_size=50, gamma=0.7)
    #scheduler['emb'] = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizers['emb'], T_0=100, T_mult=2, eta_min=1e-6)
    #scheduler['dbenc'] = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizers['dbenc'], T_0=100, T_mult=2, eta_min=1e-6)
    total_loss = 0.0
    effective_batch = 0

    max_norm = 2.0

    all_preds = []
    all_labels = []

    for step, batch in enumerate(tqdm(dataloader, desc="Online Training + Eval")):
        current_lr = scheduler['emb'].get_last_lr()[0]
        #print(f"[step {step}] lr={current_lr:.6f}")
        optimizers['emb'].zero_grad()
        optimizers['dbenc'].zero_grad()
        
        x, _, _ = batch
        emb = models['emb'](x)
        output = models['dbenc'](x, emb)

        if output['logits'].numel() > 0:
            prob = torch.sigmoid(output['logits'])

            if binarize > 0:
                preds = (prob > thres).squeeze(dim=1).long()
                ref = output['true'].squeeze(dim=1)
            else:
                preds = prob.gt(thres).sum(dim=1)
                ref = output['true'].gt(thres).sum(dim=1)

            all_preds.append(preds.detach().cpu().numpy())
            all_labels.append(ref.detach().cpu().numpy())

            loss = criterion(output['logits'], output['true'].float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(models['emb'].parameters(), max_norm=max_norm)
            torch.nn.utils.clip_grad_norm_(models['dbenc'].parameters(), max_norm=max_norm)
            optimizers['emb'].step()
            optimizers['dbenc'].step()

            scheduler['emb'].step()
            scheduler['dbenc'].step()

            total_loss += loss.item()
            effective_batch += 1


    avg_loss = total_loss / max(effective_batch, 1)

    return avg_loss, np.concatenate(all_labels, axis=0), np.concatenate(all_preds, axis=0)


def train_and_eval():
    target_flag = 'entity' + (f'_bin{binarize}' if binarize > 0 else '')

    torch.manual_seed(2025)

    with open('train_test_split.json') as f:
        sp = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_epochs = 10

    for split_id in sp.keys():
        expdir = f'exp/{target_flag}/{split_id}'
        os.makedirs(expdir,exist_ok=True)
        print(split_id)
        # Preparation of data
        # session_embeddings: List[Tensor(num_events, 384)]
        # labels: List[int]
        train_dataset = SessionDataset(sp[split_id]['train'])
        test_dataset = SessionDataset(sp[split_id]['test'])

        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=16, collate_fn=collate_fn)

        embedding_dim = 384

        models = {}
        models['emb'] = EventEmbeddingModel(output_dim=embedding_dim,cause_embed_dim=0,app_embed_dim=0).to(device)
        models['dbenc'] = EntityRelevanceEstimator(binarize=binarize).to(device)
        optimizers = {}
        optimizers['emb'] = torch.optim.Adam(models['emb'].parameters(), lr=1e-4)
        optimizers['dbenc'] = torch.optim.Adam(models['dbenc'].parameters(), lr=1e-4)
        criterion = nn.BCEWithLogitsLoss()
        #criterion = nn.BCEWithLogitsLoss(pos_weight=train_dataset.get_pos_weight().to(device))

        log_path = os.path.join(expdir, 'train.log')
        logger = utils.setup_logger(log_path=log_path)

        schedulers = {
            'emb': torch.optim.lr_scheduler.CosineAnnealingLR(optimizers['emb'], T_max=num_epochs),
            'dbenc': torch.optim.lr_scheduler.CosineAnnealingLR(optimizers['dbenc'], T_max=num_epochs),
        }

        for epoch in range(1,num_epochs+1):
            logger.info(f"Epoch {epoch}")

            train_loss = train_model(models, train_loader, optimizers, criterion)

            schedulers['emb'].step()
            schedulers['dbenc'].step()
            
            all_labels, all_preds = evaluate_model(models, test_loader, binarize)

            m = utils.eval_score(all_labels,all_preds)
            logger.info(f"Train Loss: {train_loss:.4f}, Test Acc: {m['acc']:.4f} Recall: {m['rec']:.4f} Precision {m['prec']:.4f} F1: {m['f1']:.4f}")


            cm = confusion_matrix(all_labels, all_preds)

            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=bin_labels, yticklabels=bin_labels)
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title(f"Confusion Matrix Epoch {epoch}")
            plt.tight_layout()
            plt.savefig(f'{expdir}/cm_{epoch}.png')
            plt.close()

            df = pd.DataFrame(all_labels, columns=["relevant_true"])
            df_preds = pd.DataFrame(all_preds, columns=["relevant_pred"])
            df_all = pd.concat([df, df_preds], axis=1)

            df_all.to_csv(f"{expdir}/predictions_epoch_{epoch}.csv", index=False)


def online_eval(online_train):
    target_flag = 'entity' + (f'_bin{binarize}' if binarize > 0 else '')

    torch.manual_seed(2025)

    with open('data/total_id_tuple.json') as f:
        sp = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_dataset = SessionDataset(sp)
    
    # Preparation of data
    # session_embeddings: List[Tensor(num_events, 384)]
    # labels: List[int]

    embedding_dim = 384

    # モデル構築
    models = {}
    models['emb'] = EventEmbeddingModel(output_dim=embedding_dim,cause_embed_dim=0,app_embed_dim=0).to(device)
    models['dbenc'] = EntityRelevanceEstimator(binarize=binarize,sim_calc="sim_scorer").to(device)

    if online_train:
        test_loader = DataLoader(test_dataset, batch_size=10, collate_fn=collate_fn)
        expdir = f'exp/{target_flag}/online_train'
        criterion = nn.BCEWithLogitsLoss()
        optimizers = {}
        optimizers['emb'] = torch.optim.Adam(models['emb'].parameters(), lr=1e-3)
        optimizers['dbenc'] = torch.optim.Adam(models['dbenc'].parameters(), lr=1e-3)
    else:
        test_loader = DataLoader(test_dataset, batch_size=16, collate_fn=collate_fn)
        expdir = f'exp/{target_flag}/no_train'

    os.makedirs(expdir,exist_ok=True)

    log_path = os.path.join(expdir, 'test.log')
    logger = utils.setup_logger(log_path=log_path)
    
    if online_train:
        train_loss, all_labels, all_preds = online_train_and_evaluate(models, test_loader, optimizers, criterion, binarize)
        logger.info(f"Train Loss: {train_loss:.4f}")
    else:
        all_labels, all_preds = evaluate_model(models, test_loader, binarize)

    m = utils.eval_score(all_labels,all_preds)
    logger.info(f"Test Acc: {m['acc']:.4f} Recall: {m['rec']:.4f} Precision {m['prec']:.4f} F1: {m['f1']:.4f}")

    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=bin_labels, yticklabels=bin_labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    if online_train:
        plt.title(f"Confusion Matrix online training")
    else:
        plt.title(f"Confusion Matrix w/o model training")
    plt.tight_layout()
    plt.savefig(f'{expdir}/cm.png')
    plt.close()

    df = pd.DataFrame(all_labels, columns=["relevant_true"])
    df_preds = pd.DataFrame(all_preds, columns=["relevant_pred"])
    df_all = pd.concat([df, df_preds], axis=1)

    df_all.to_csv(f"{expdir}/predictions.csv", index=False)


if __name__ == '__main__':

    for binarize in [0,1,2]:
        if binarize == 0:
            bin_labels = ["0", "1", "2"]
        elif binarize == 1:
            bin_labels = ["0", "(1,2)"]
        elif binarize == 2:
            bin_labels = ["(0,1)", "2"]
        
        train_and_eval()
        #online_eval(online_train=False)
        #online_eval(online_train=True)

