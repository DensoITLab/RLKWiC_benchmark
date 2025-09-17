import numpy as np
import json
from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

import fasttext

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

#LM_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'
LM_NAME = "all-MiniLM-L6-v2"


class EventEmbeddingModel(nn.Module):
    def __init__(self, text_embedding_dim=384, cause_embed_dim=16, app_embed_dim=16, output_dim=128, max_length=64, use_fusion=False):
        super().__init__()

        self.model = 'sentenceBERT'

        # 1. causeラベルの一覧（順序がone-hotのインデックスに影響）
        with open('data/metadata.json') as f:
            meta = json.load(f)
            self.CAUSES = list(meta['cause'].keys())
            self.ACTIVE_APPS = list(meta['active_app'].keys())
        cause_onehot_dim = len(self.CAUSES)
        app_onehot_dim = len(self.ACTIVE_APPS)

        if self.model == 'sentenceBERT':
            # 2. Sentence-BERTモデルの読み込み
            self.sbert = SentenceTransformer(LM_NAME)
            self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/"+LM_NAME)
            self.max_length = max_length
            assert max_length <= 512
            text_emb_dim0 = self.sbert.get_sentence_embedding_dimension() #384
        elif self.model == 'fasttext':
            self.ft = fasttext.load_model('model/cc.en.300.bin')
            self.text_embedding_dim = text_embedding_dim
            text_emb_dim0 = 300

        self.output_dim = output_dim

        if text_emb_dim0 == text_embedding_dim:
            self.text_emb_proj = nn.Identity()
        else:
            self.text_emb_proj = nn.Sequential(
                nn.Linear(text_emb_dim0,text_embedding_dim)
            )

        if cause_embed_dim != 0:
            # one-hot cause → embedding表現
            self.cause_mlp = nn.Sequential(
                nn.Linear(cause_onehot_dim, cause_embed_dim),
            )
        else:
            self.cause_mlp = None

        if app_embed_dim != 0:
            # one-hot app → embedding表現
            self.app_mlp = nn.Sequential(
                nn.Linear(app_onehot_dim, app_embed_dim),
            )
        else:
            self.app_mlp = None

        self.use_fusion = use_fusion
        if self.use_fusion:
            # 最終融合ベクトルをさらに圧縮・活用する層（任意）
            self.fusion_mlp = nn.Sequential(
                nn.Linear(text_embedding_dim + cause_embed_dim + app_embed_dim, output_dim)  # 出力次元（例：検索用ベクトル）
            )
        else:
            assert output_dim == text_embedding_dim + cause_embed_dim + app_embed_dim, f'{output_dim} != {text_embedding_dim + cause_embed_dim + app_embed_dim}'

    def get_embeddings_dim(self):
        return self.output_dim

    def cause_to_one_hot(self, causes: List[str]) -> np.ndarray:
        vec = np.zeros((len(causes),len(self.CAUSES)), dtype=np.float32)
        for i, cause in enumerate(causes):
            assert cause in self.CAUSES, cause
            vec[i,self.CAUSES.index(cause)] = 1.0
        return torch.from_numpy(vec)

    def app_to_one_hot(self, apps: List[str]) -> np.ndarray:
        vec = np.zeros((len(apps),len(self.ACTIVE_APPS)), dtype=np.float32)
        for i, app in enumerate(apps):
            if app != '':
                assert app in self.ACTIVE_APPS, app
                vec[i,self.ACTIVE_APPS.index(app)] = 1.0
        return torch.from_numpy(vec)

    def build_text_for_embedding(self, event: Dict, event_prefix:str = "This event is about ", reference_prefix:str="Reference is ") -> str:
        cause, title, domain = event["cause"], event["title"], event["domain"]
        text = []
        if title != "":
            text.append(f"{event_prefix}{title}.")
        if domain != "":
            text.append(f"{reference_prefix}{domain}.")
        return " ".join(text)

    def text_to_fasttext_vec(self, text: str) -> np.ndarray:
        words = text.split()
        vecs = [self.ft.get_word_vector(w) for w in words if w]
        if not vecs:
            return np.zeros(self.text_embedding_dim, dtype=np.float32)
        return np.mean(vecs, axis=0)

    def forward(self, batch_of_events: List[List[Dict]]) -> List[torch.Tensor]:
        """
        Args:
            batch_of_events: List of batches, where each batch is a List[Dict]
                            (e.g., shape: B batches × Ni events per batch)
        Returns:
            List[Tensor]: List of embeddings, one tensor per batch
                        (e.g., [Tensor(N1, output_dim), Tensor(N2, output_dim), ...])
        """
        # 1. 全イベントをまとめて処理
        flat_events = [event for events in batch_of_events for event in events]
        sentences = [self.build_text_for_embedding(e) for e in flat_events]
        causes = [e["cause"] for e in flat_events]
        apps = [e["active_app"] for e in flat_events]

        if self.model == 'sentenceBERT':
            # 2. トークナイズとベクトル化
            inputs = self.tokenizer(
                sentences, max_length=self.max_length, padding=True, truncation=True, return_tensors="pt"
            )
            inputs = {k: v.to(self.sbert.device) for k, v in inputs.items()}
            text_embeddings = self.sbert.forward(input=inputs)["sentence_embedding"]  # (total_N, 384)
        elif self.model == 'fasttext':
            text_embs = [self.text_to_fasttext_vec(s) for s in sentences]
            text_embeddings = torch.tensor(text_embs, dtype=torch.float32).to('cuda')

        aux_vec = None
        if self.cause_mlp is not None:
            cause_onehot = self.cause_to_one_hot(causes).to('cuda')
            cause_vec = self.cause_mlp(cause_onehot)  # (total_N, cause_embed_dim)
            aux_vec = cause_vec

        if self.app_mlp is not None:
            app_onehot = self.app_to_one_hot(apps).to('cuda')
            app_vec = self.app_mlp(app_onehot)  # (total_N, cause_embed_dim)
            if aux_vec is not None:
                aux_vec = torch.cat([aux_vec, app_vec], dim=-1)
            else:
                aux_vec = app_vec

        if aux_vec is None:
            output = self.text_emb_proj(text_embeddings)
        else:
            output = torch.cat([self.text_emb_proj(text_embeddings), aux_vec], dim=-1)  # (total_N, 384 + cause_embed_dim+app_embed_dim)

        if self.use_fusion:
            output = self.fusion_mlp(output)  # (total_N, output_dim)

        # 3. バッチ境界を復元して分割
        seq_len = [len(events) for events in batch_of_events]
        max_len = max(seq_len)
        output_padded = torch.zeros((len(seq_len),max_len,self.output_dim),dtype=torch.float32).to('cuda')
        split_outputs = torch.split(output, seq_len)  # List[Tensor(N1, d), Tensor(N2, d), ...]
        for b in range((len(seq_len))):
            output_padded[b,0:seq_len[b],:] = split_outputs[b]
        return output_padded # (B,max_len,output_dim)
