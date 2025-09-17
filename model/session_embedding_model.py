import numpy as np
import json
from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

import fasttext

from .event_embedding_model import EventEmbeddingModel
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

class SessionEmbeddingModel(EventEmbeddingModel):
    def __init__(self, text_embedding_dim=384, cause_embed_dim=16, app_embed_dim=16, output_dim=128, max_length=512, use_fusion=False):
        super().__init__(text_embedding_dim=text_embedding_dim, cause_embed_dim=cause_embed_dim, app_embed_dim=app_embed_dim,
                          output_dim=output_dim, max_length=max_length, use_fusion=use_fusion)


    def forward(self, batch_of_events: List[List[Dict]]) -> torch.Tensor:
        """
        Args:
            batch_of_events: List of batches, where each batch is a List[Dict]
                            (e.g., shape: B batches × Ni events per batch)
        Returns:
            Tensor: embeddings vector for all events, i.e., session
        """
        sentences = []
        cause_onehot = torch.zeros(len(batch_of_events),len(self.CAUSES)).to('cuda')
        app_onehot = torch.zeros(len(batch_of_events),len(self.ACTIVE_APPS)).to('cuda')


        for b, events in enumerate(batch_of_events):
            # per session
            sentences_s = [self.build_text_for_embedding(e,event_prefix="",reference_prefix="") for e in events]
            sentences_s = [s if len(s)<50 else s[0:50] for s in sentences_s]

            counter = Counter(sentences_s)

            sorted_items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
            #print(sorted_items)
            sorted_titles = [item for item, count in sorted_items if count >= 2]


            #sentences.append(' '.join([s for s in sentences if s in sorted_titles]))
            sentences.append(' '.join(sorted_titles)) # BOW

            causes = [e["cause"] for e in events]
            cause_onehot_s = self.cause_to_one_hot(causes).to('cuda')
            cause_onehot[b,:] = torch.sum(cause_onehot_s,dim=0)/len(events)

            apps = [e["active_app"] for e in events]
            app_onehot_s = self.app_to_one_hot(apps).to('cuda')
            app_onehot[b,:] = torch.sum(app_onehot_s,dim=0)/len(events)

        # 2. トークナイズとベクトル化
        inputs = self.tokenizer(
            sentences, max_length=self.max_length, padding=True, truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.sbert.device) for k, v in inputs.items()}
        text_embeddings = self.sbert.forward(input=inputs)["sentence_embedding"]  # (1, 384)

        cause_vec = self.cause_mlp(cause_onehot)  # (1, cause_embed_dim)
        app_vec = self.app_mlp(app_onehot)  # (1, app_embed_dim)

        output = torch.cat([self.text_emb_proj(text_embeddings), cause_vec, app_vec], dim=-1)  # (total_N, 384 + cause_embed_dim+app_embed_dim)

        if self.use_fusion:
            output = self.fusion_mlp(output)  # (1, output_dim)

        return output

class SimpleSessionClassifier(nn.Module):
    def __init__(self, input_dim=400, output_dim=1):
        super().__init__()

        if output_dim > 1:
            self.fc = nn.Sequential(
                nn.Linear(input_dim, output_dim*2),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(output_dim*2, output_dim)
            )
        else:
            self.fc = nn.Linear(input_dim, output_dim)
        
    def forward(self, x, mask=None):
        """
        x: (batch_size, input_dim)
        """
        return self.fc(x).squeeze(-1)  # (batch_size,)
