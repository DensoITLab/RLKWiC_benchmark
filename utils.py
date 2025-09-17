import os
import math
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import logging

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, jaccard_score
from sklearn.utils.multiclass import type_of_target

def load_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def setup_logger(log_path: str, level=logging.INFO, name: str = None) -> logging.Logger:
    """
    ログ出力をセットアップする関数

    Parameters:
        log_path (str): ログファイルのパス
        level (int): ログレベル（例：logging.INFO）
        name (str or None): 任意のロガー名。Noneならルートロガー。

    Returns:
        logging.Logger: セットアップ済みロガー
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 既存のハンドラをすべて除去（特にJupyterや複数実行時に重要）
    if logger.hasHandlers():
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_path, mode='w')
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger


def eval_score(all_labels, all_preds, average='macro', active_classes=None):
    metrics = {}
    is_multilabel = all_labels.ndim == 2 and type_of_target(all_labels) == 'multilabel-indicator'
    if is_multilabel:
        metrics['jaccard_score'] = jaccard_score(all_labels, all_preds,average=average,labels=active_classes)
    else:
        metrics['acc'] = accuracy_score(all_labels, all_preds)
    metrics['f1'] = f1_score(all_labels, all_preds,zero_division=0,average=average,labels=active_classes)
    metrics['rec'] = recall_score(all_labels, all_preds,zero_division=0,average=average,labels=active_classes)
    metrics['prec'] = precision_score(all_labels, all_preds,zero_division=0,average=average,labels=active_classes)
    return metrics

def find_best_threshold_per_class(logits, y_true, metric='f1', thresholds=None):
    """
    各クラスに対して最適な閾値を探索します。

    Parameters:
    - logits: Tensor (N, C) - sigmoid前の出力
    - y_true: Tensor (N, C) - ground truth (0 or 1)
    - metric: 'f1' or 'jaccard'
    - thresholds: list or tensor of threshold values to scan (default: 0.05 ~ 0.95)

    Returns:
    - best_thresholds: List[float] - クラスごとの最適閾値
    - best_scores: List[float] - クラスごとのベストスコア
    """

    if thresholds is None:
        thresholds = torch.linspace(0.3, 0.7, steps=9)

    probs = torch.sigmoid(logits).cpu().detach().numpy()  # (N, C)
    y_true = y_true.cpu().detach().numpy()  # (N, C)

    if probs.ndim == 1:
        probs = np.expand_dims(probs,axis=1)
        y_true = np.expand_dims(y_true,axis=1)

    n_classes = probs.shape[1]
    best_thresholds = []
    best_scores = []

    for c in range(n_classes):
        y_true_c = y_true[:, c]
        if y_true_c.sum() == 0:
                    best_thresholds.append(0.5)
                    best_scores.append(0.0)
                    continue
        
        best_score = -1
        best_thresh = 0.5  # fallback
                    
        for t in thresholds:
            y_pred_c = (probs[:, c] > t.item()).astype(int)

            try:
                if metric == 'f1':
                    score = f1_score(y_true_c, y_pred_c, zero_division=0)
                elif metric == 'jaccard':
                    score = jaccard_score(y_true_c, y_pred_c, zero_division=0)
                else:
                    raise ValueError("Unsupported metric. Use 'f1' or 'jaccard'.")
            except Exception as e:
                score = 0.0  # fallback

            if score > best_score:
                best_score = score
                best_thresh = t.item()

        best_thresholds.append(best_thresh)
        best_scores.append(best_score)

    return best_thresholds, best_scores


def plot_confusion_matrix(cm, expdir, epoch, bin_labels=["False", "True"]):

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=bin_labels, yticklabels=bin_labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix (Epoch {epoch})")
    plt.tight_layout()
    plt.savefig(f'{expdir}/cm_{epoch}.png')
    plt.close()


def plot_multilabel_confusion_matrices(cm, labels, expdir, epoch, bin_labels=["False", "True"]):
    num_labels = len(labels)


    # グリッドサイズの自動決定（3列 × ⌈n/3⌉行）
    cols = 3
    rows = math.ceil(num_labels / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()  # 1次元化して扱いやすく

    for i, label in enumerate(labels):
        ax = axes[i]
        sns.heatmap(cm[i], annot=True, fmt="d", cmap="Blues",
                    xticklabels=bin_labels,
                    yticklabels=bin_labels,
                    ax=ax)
        ax.set_title(f"Confusion Matrix: {label}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    # 余ったサブプロットを非表示にする（空欄を埋めない）
    for j in range(num_labels, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(f"Multilabel Confusion Matrices (Epoch {epoch})", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # suptitleが被らないよう調整

    os.makedirs(expdir, exist_ok=True)
    plt.savefig(f"{expdir}/confusion_matrices_epoch_{epoch}.png")
    plt.close()

