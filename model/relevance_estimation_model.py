import json
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from .event_embedding_model import LM_NAME

def ordinal_targets(y, num_classes=3):
    """
    y: (batch_size,) int tensor (0, 1, 2)
    → (batch_size, num_classes - 1) の 0/1 ターゲット（しきい値を超えたか）
    """
    return torch.tensor([[1 if label >= k + 1 else 0 for k in range(num_classes - 1)] for label in y],
                        dtype=torch.float32, device=y.device)

class CosSimScorer(nn.Module):
    def __init__(self,binarize):
        super().__init__()
        if binarize > 0:
            # cosine similarity → logit に変換するパラメータ（学習対象）
            self.scale = nn.Parameter(torch.tensor(1.0))
            self.bias = nn.Parameter(torch.tensor(0.0))
        else:
            # cosine similarity → 2ロジットに変換（しきい値: score ≥ 1, score ≥ 2）
            self.scale = nn.Parameter(torch.tensor(1.0))
            self.bias = nn.Parameter(torch.tensor([0.0, 1.0]))  # 2クラス分のバイアス

    def forward(self, a, b):
        cos_sim = torch.cosine_similarity(a,b,dim=1).unsqueeze(1) # shape: (batch_size, 1)
        logit = self.scale * cos_sim + self.bias # broadcasting → shape: (batch_size, 1 if binarize > 0 else 2)
        return logit
    
    def get_param(self):
        return (self.scale,self.bias)


class SimilarityScorer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim * 4, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim)  # 出力はロジット（BCEWithLogitsLoss用）
        )

    def forward(self, a, b):
        # 特徴ベクトル構成
        v = torch.cat([a, b, torch.abs(a - b), a * b], dim=-1)
        return self.fc(v)
    
    def get_paramm(self):
        return self.fc


class EntityRelevanceEstimator(nn.Module):
    def __init__(self,binarize,sim_calc='cos_sim'):
        super().__init__()
        with open('data/label/entity_abstract.json','rt',encoding='utf8') as f:
            self.abst = json.load(f)
        self.sbert = SentenceTransformer(LM_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/"+LM_NAME)
        self.max_length = 512

        if sim_calc == 'cos_sim':
            self.scorer = CosSimScorer(binarize=binarize)
        elif sim_calc == 'sim_scorer':
            self.scorer = SimilarityScorer(self.sbert.get_sentence_embedding_dimension(),2 if binarize == 0 else 1)

        self.binarize = binarize
    
    def get_scorer_param(self):
        return self.scorer.get_param()

    def get_abstract(self,entity):
        if entity in self.abst:
            b = self.abst[entity]['results']['results']['bindings']
            for b in b:
                if b["o"]["xml:lang"] == 'en':
                    return b["o"]["value"]
        return entity.split('/')[-1]        

    def encode(self,sentences):
        inputs = self.tokenizer(
            sentences, max_length=self.max_length, padding=True, truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.sbert.device) for k, v in inputs.items()}
        return self.sbert.forward(input=inputs)["sentence_embedding"]  # (total_N, 384)

    def forward(self,events,emb):
        res = {'cossim':[], 'logits': [], 'true': []}
        for b in range(len(events)):
            for ev in range(1,len(events[b])):
                if "recom" in events[b][ev]:
                    rec = events[b][ev]["recom"]
                    emb_mean = torch.mean(emb[b,0:ev,:],dim=0,keepdim=True)
                    for r in rec:
                        abst = self.get_abstract(r['entity'])
                        if abst is not None:
                            emb_dbpedia = self.encode(abst)
                            logit = self.scorer(emb_mean,emb_dbpedia)
                            res['logits'].append(logit)
                            if self.binarize == 0:
                                res['true'].append(r['score'])  # 0/1/2
                            elif self.binarize == 1:
                                res['true'].append(torch.tensor([1 if r['score'] != 0 else 0]).to(emb.device))  # 0/(1,2)
                            elif self.binarize == 2:
                                res['true'].append(torch.tensor([0 if r['score'] == 0 or r['score'] == 1 else 1]).to(emb.device))  # (0,1)/2
        if self.binarize > 0:
            res['true'] = torch.stack(res['true']) if len(res['true']) > 0 else torch.tensor([])
        else:
            res['true'] = ordinal_targets(torch.tensor(res['true']).to(emb.device), num_classes=3)

        if len(res['logits']) > 0:
            res['logits'] = torch.cat(res['logits'], dim=0)   # (B, 1 or 2)
        else:
            res['logits'] = torch.empty((0, 2), device=emb.device)        
        return res
