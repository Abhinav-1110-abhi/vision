import torch
import torch.nn as nn

from .patch_embedding import PatchEmbedding
from .encoder import TransformerEncoder
from .mlp_head import MLP_Head


class VisionTransformer(nn.Module):
    def __init__(self, EMBED_DIM, PATCH_SIZE, NUM_PATCHES, ATTENTION_HEADS, 
                 TRANSFORMER_LAYERS, MLP_NODES, NUM_CLASSES, IN_CHANNELS=1):
        super().__init__()
        self.patch_embedding = PatchEmbedding(EMBED_DIM, PATCH_SIZE, IN_CHANNELS)
        self.cls_token = nn.Parameter(torch.randn(1, 1, EMBED_DIM))
        self.position_embedding = nn.Parameter(torch.randn(1, NUM_PATCHES+1, 
                                                           EMBED_DIM))
        self.transformer_encoders = nn.Sequential(*[TransformerEncoder(EMBED_DIM, 
                                                                       ATTENTION_HEADS, 
                                                                       MLP_NODES) 
                                                    for _ in range(TRANSFORMER_LAYERS)])
        self.mlp_head =  MLP_Head(EMBED_DIM, MLP_NODES, NUM_CLASSES)
        
    def forward(self, x):
        x = self.patch_embedding(x)
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.position_embedding
        x = self.transformer_encoders(x)
        x = self.mlp_head(x)
        return x
        