import json
import torch
import torch.nn as nn

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.size()
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        pos_emb = self.pos_embedding(positions)  # (batch_size, seq_len, d_model)
        return x + pos_emb

class PositionalEncoding(nn.Module):
    def __init__(self, max_len:int, d_model:int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerSessionClassifier(nn.Module):
    def __init__(self, input_dim=400, nhead=4, hidden_dim=256, num_layers=2, output_dim=1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, dim_feedforward=hidden_dim, batch_first=True)

        with open('data/metadata.json') as f:
            meta = json.load(f)
            max_len = meta['events_per_session']['max']

        self.pos_encoding = PositionalEncoding(max_len=max_len, d_model=input_dim)
        #self.pos_encoding = LearnablePositionalEncoding(max_len=max_len, d_model=input_dim)

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        if output_dim > 1:
            self.fc = nn.Sequential(
                nn.Linear(input_dim, output_dim*2),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(output_dim*2, output_dim)
            )
        else:
            self.fc = nn.Linear(input_dim, output_dim)
        
    def _masked_mean(self,x, mask):
        """
        x: (B, T, D)
        mask: (B, T) → 1 = 実データ, 0 = パディング
        """
        mask = mask.unsqueeze(-1).type_as(x)  # (B, T, 1)
        x = x * mask                          # パディング位置を0にする
        summed = x.sum(dim=1)                # (B, D)
        lengths = mask.sum(dim=1)            # (B, 1)
        return summed / lengths.clamp(min=1.0)  # 安全に割る


    def forward(self, x, mask=None):
        """
        x: (batch_size, seq_len, input_dim)
        mask: (batch_size, seq_len) → optional, for padding
        """
        if mask is not None:
            key_padding_mask = ~mask  # True = padding
        else:
            key_padding_mask = None

        x = self.pos_encoding(x)
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)  # same shape
        x = self._masked_mean(x,mask)
        return self.fc(x).squeeze(-1)  # (batch_size,)
