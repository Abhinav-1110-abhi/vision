#%%
#import required libraries
import torch
import torchvision
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torch.utils.data as dataloader
import torch.nn as nn

from vit import VisionTransformer
# %%
### Initialize the hyper-parameters

BATCH_SIZE = 64
NUM_CLASSES = 10
IMG_SIZE = 28
PATCH_SIZE = 7
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2
ATTENTION_HEADS = 12 # Heads
EMBED_DIM = 768 # D
TRANSFORMER_LAYERS = 12 # Layers
MLP_NODES = 3072 # MLP size
EPOCHS = 10
# %%
# Transformation of PIL images to tensors
transform = transforms.Compose([transforms.ToTensor()])

# Load data
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, 
                                           download=True, transform=transform)
val_dataset = torchvision.datasets.MNIST(root='./data', train=False, 
                                         download=True, transform=transform)

# Prepare the data in batches for training and validation
train_loader = dataloader.DataLoader(dataset=train_dataset, 
                                   batch_size=BATCH_SIZE, shuffle=True)

val_loader = dataloader.DataLoader(dataset=val_dataset, 
                                 batch_size=BATCH_SIZE, shuffle=False)

#%%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VisionTransformer(EMBED_DIM, PATCH_SIZE, NUM_PATCHES, ATTENTION_HEADS,
                          TRANSFORMER_LAYERS, MLP_NODES,NUM_CLASSES
                          ).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

#%%
# Train ViT
for i in range(EPOCHS):
    train_loss = 0.0
    total_images = 0
    correct_images = 0
    train_accuracy = 0
    model.train()
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        predictions = torch.argmax(outputs, dim=1)
        correct_predictions = (predictions == labels).sum().item()
        correct_images +=correct_predictions
        total_images+= predictions.size(0)
        
    print(f"Accuracy of ViT = {correct_images/total_images*100}")
# %%
