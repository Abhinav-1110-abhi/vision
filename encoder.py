# Part 2: Transformer Encoder Block

import torch.nn as nn

class TransformerEncoder(nn.Module):
    def __init__(self, EMBED_DIM, ATTENTION_HEADS, MLP_NODES):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(EMBED_DIM)
        self.multihead_attention = nn.MultiheadAttention(embed_dim=EMBED_DIM, 
                                                         num_heads=ATTENTION_HEADS,
                                                         batch_first=True)
        self.layer_norm2 = nn.LayerNorm(EMBED_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(EMBED_DIM, MLP_NODES),
            nn.GELU(),
            nn.Linear(MLP_NODES, EMBED_DIM)
        )
        
    def forward(self, x):
        x = x + self.multihead_attention(self.layer_norm1(x),
                                         self.layer_norm1(x),
                                         self.layer_norm1(x))[0]
        x = x + self.mlp(self.layer_norm2(x))
        return x