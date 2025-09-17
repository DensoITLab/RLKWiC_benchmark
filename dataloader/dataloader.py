import numpy as np
import json
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from typing import List

class SessionDataset(Dataset):
    def __init__(self, id_tuple: List):
        event = [None]
        session = [None]
        for p in range(1,9):
            with open(f'data/p{p}/json_files/3_events.json') as f:
                event.append(json.load(f))

            with open(f'data/p{p}/json_files/2_sessions.json') as f:
                session.append(json.load(f))
        
        self.id_tuple = id_tuple
        self.event = event
        self.session = session

    def get_labels(self):
        return ['in_context']

    def get_dim(self):
        return 1
    
    def get_pos_weight(self):
        pos_cnt = 0
        neg_cnt = 0
        for t in self.id_tuple:
            if self.get_flags(t):
                pos_cnt += 1
            else:
                neg_cnt += 1
        pos_weight_np = neg_cnt / (pos_cnt + 1e-6)
        return torch.tensor(pos_weight_np, dtype=torch.float32)

    def get_events(self, id_tuple):
        p,c,s = id_tuple
        #events = [self.event[p][str(x)] for x in self.session[p][c][s]['events_list']]
        events = [self.event[p][str(x)] for x in self.session[p][c][s]['events_list'] if self.event[p][str(x)]['title'] != "" and self.event[p][str(x)]['title'] != "@|@|@"]
        if len(events) == 0:
            return [self.event[p][str(self.session[p][c][s]['events_list'][0])]]
        return events

    def get_flags(self, id_tuple):
        p,c,s = id_tuple
        return self.session[p][c][s]['in_context']

    def __len__(self):
        return len(self.id_tuple)

    def __getitem__(self, idx):
        return self.get_events(self.id_tuple[idx]), self.get_flags(self.id_tuple[idx])

class SessionDataset_KWA(SessionDataset):
    def __init__(self, id_tuple: List, filter_incontext):
        super().__init__(id_tuple)
        with open('data/metadata.json') as f:
            meta = json.load(f)
            self.KWA_s = list(meta["KW_action(s)"].keys())
        
        if filter_incontext:
            filtered = []
            for x in self.id_tuple:
                if super().get_flags(x):
                    filtered.append(x)
            print(f'target is only in_context data {len(self.id_tuple)}-->{len(filtered)}')
            self.id_tuple = filtered

    def get_labels(self):
        return self.KWA_s

    def get_dim(self):
        return 12

    def get_pos_weight(self):
        pos_cnt = np.zeros(self.get_dim(),dtype=np.float32)
        neg_cnt = len(self.id_tuple)*np.ones(self.get_dim(),dtype=np.float32)
        for t in self.id_tuple:
            pos_cnt += self.get_flags(t)
        neg_cnt -= pos_cnt
        pos_weight_np = neg_cnt / (pos_cnt + 1e-6)
        return torch.tensor(pos_weight_np, dtype=torch.float32)

    def actions_to_multilabel_vector(self, on_flags):
        vec = np.zeros(len(self.KWA_s), dtype=np.float32)
        for flag in on_flags:
            if flag in self.KWA_s:
                idx = self.KWA_s.index(flag)
                vec[idx] = 1.0
        return vec

    def get_flags(self, id_tuple):
        p,c,s = id_tuple
        return self.actions_to_multilabel_vector(self.session[p][c][s]["KW_action(s)"])


def collate_fn(batch):
    sessions, labels = zip(*batch)
    lengths = [len(s) for s in sessions]
    max_len = max(lengths)

    mask = torch.stack([torch.tensor([1]*l + [0]*(max_len - l), dtype=torch.bool) for l in lengths])  # (B, max_len)
    return (
        sessions, 
        torch.tensor(np.stack(labels), dtype=torch.float32), 
        mask
    )

