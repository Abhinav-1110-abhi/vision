# Part 1: Implementing the Patch Embedding Layer

import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, EMBED_DIM, PATCH_SIZE):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels=1, # MNIST images are grayscale
                                     out_channels=EMBED_DIM, 
                                     kernel_size=PATCH_SIZE, 
                                     stride=PATCH_SIZE)
        
    def forward(self, x):
        x = self.patch_embed(x) # torch.Size([BATCH_SIZE, EMBED_DIM, IMAGE_SIZE//PATCH_SIZE, IMAGE_SIZE//PATCH_SIZE])
        x = x.flatten(2) # torch.Size([BATCH_SIZE, EMBED_DIM, NUM_PATCHES])
        x = x.transpose(1, 2) # torch.Size([BATCH_SIZE, NUM_PATCHES, EMBED_DIM]) ---> (batch, sequence, features) == "batch_first = ture"  
        return x