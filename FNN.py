# Part 3: MLP Head for Classification

import torch.nn as nn


class MLP_Head(nn.Module):
    def __init__(self, EMBED_DIM, MLP_NODES, NUM_CLASSES):
        super().__init__()
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(EMBED_DIM),
            nn.Linear(EMBED_DIM, MLP_NODES),
            nn.Linear(MLP_NODES, NUM_CLASSES)
        )
        
    def forward(self, x):
        x = x[:, 0, :]  # Take the representation of the [CLS] token
        x = self.mlp_head(x)
        return x