#%%
#import required libraries
import argparse
import os
import sys

import torch
import torchvision
import torchvision.transforms as transforms
import torch.utils.data as dataloader
import torch.nn as nn

from engine import evaluate, train_one_epoch
from visualize import show_predictions, show_samples
from models.vit import VisionTransformer
# %%
### Read the hyper-parameters from the command line (see: python train_vit.py --help)

parser = argparse.ArgumentParser(description="Train a Vision Transformer from scratch",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)

# Data
parser.add_argument("--dataset", default="CIFAR10", choices=["MNIST", "CIFAR10", "CIFAR100"],
                    help="dataset to train on")
parser.add_argument("--data-root", default="./data", help="folder for the datasets")
parser.add_argument("--val-size", type=int, default=5000,
                    help="training images held out for validation")
parser.add_argument("--no-augment", action="store_true",
                    help="train without data augmentation")

# Model
parser.add_argument("--patch-size", type=int, default=4, help="patch size in pixels")
## These default values are directly choosen from the ViT paper. This is ViT-B model.
parser.add_argument("--heads", type=int, default=12, help="attention heads")
parser.add_argument("--embed-dim", type=int, default=768, help="embedding size (D)")
parser.add_argument("--layers", type=int, default=12, help="transformer layers")
parser.add_argument("--mlp-nodes", type=int, default=3072, help="MLP size")

# Training
parser.add_argument("--epochs", type=int, default=10, help="training epochs")
parser.add_argument("--batch-size", type=int, default=64, help="images per batch")
parser.add_argument("--lr", type=float, default=1e-4, help="peak learning rate")
parser.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay")
parser.add_argument("--warmup-fraction", type=float, default=0.1,
                    help="share of the training steps used for warmup")
parser.add_argument("--patience", type=int, default=10,
                    help="stop after this many epochs in a row without a better "
                         "validation accuracy; 0 turns early stopping off")
parser.add_argument("--seed", type=int, default=42,
                    help="seed for the starting weights and batch order")
parser.add_argument("--checkpoint", default=None,
                    help="where to save the best model; if not set, "
                         "checkpoints/best_vit_<dataset>.pth is used")
parser.add_argument("--show-plots", action="store_true",
                    help="also open the plots in a window; the script waits until you close it")

# In a notebook / "#%%" cell there is no command line, so use the default values
in_notebook = "ipykernel" in sys.modules
args = parser.parse_args([] if in_notebook else None)

if not 0 <= args.warmup_fraction < 1:
    parser.error("--warmup-fraction must be at least 0 and less than 1")
if args.patience < 0:
    parser.error("--patience must be 0 or more")
if args.embed_dim % args.heads != 0:
    parser.error("--embed-dim must be divisible by --heads")
if args.checkpoint is None:
    args.checkpoint = f"checkpoints/best_vit_{args.dataset.lower()}.pth"
os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)

# Plots are saved in figures/ and named after the checkpoint
run_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
show_plots = args.show_plots or in_notebook

torch.manual_seed(args.seed)
print(args)
# %%
# Transformation of PIL images to tensors
transform = transforms.Compose([transforms.ToTensor()])

# Load data, split training data for training and validation
dataset_class = getattr(torchvision.datasets, args.dataset) # e.g. torchvision.datasets.CIFAR10
train_dataset = dataset_class(root=args.data_root, train=True,
                              download=True, transform=transform)
test_dataset = dataset_class(root=args.data_root, train=False,
                             download=True, transform=transform)

# Read the image size, channels and number of classes from the data
image, _ = train_dataset[0]               # shape: (channels, height, width)
IN_CHANNELS, IMG_SIZE, _ = image.shape    # assumes square images
NUM_CLASSES = len(train_dataset.classes)

if IMG_SIZE % args.patch_size != 0:
    parser.error(f"--patch-size must divide the image size ({IMG_SIZE})")
NUM_PATCHES = (IMG_SIZE // args.patch_size) ** 2

# Hold out part of the training data for validation (fixed seed = same split every run)
train_dataset, val_dataset = dataloader.random_split(
    train_dataset, [len(train_dataset) - args.val_size, args.val_size],
    generator=torch.Generator().manual_seed(42))

# Normalization: calculate the mean and standard deviation of each colour channel, let say you have RGB image then mean, std has 3 values each per one channel
# using only the training images (not validation or testing)
pixels = torch.as_tensor(train_dataset.dataset.data[train_dataset.indices])
pixels = pixels.reshape(-1, IN_CHANNELS) / 255  # one row per pixel, values from 0 to 1
MEAN, STD = pixels.mean(dim=0).tolist(), pixels.std(dim=0).tolist()
del pixels # free the memory
print(f"Mean = {MEAN}, Std = {STD}")

# Use the same normalization for training, validation and testing
transform = transforms.Compose([transform, transforms.Normalize(MEAN, STD)])
train_dataset.dataset.transform = transform # val_dataset shares this dataset
test_dataset.transform = transform

# Data augmentation: only for the training images, never for validation or testing
if not args.no_augment:
    augmentations = [transforms.RandomCrop(IMG_SIZE, padding=4)] # shift by up to 4 pixels
    if args.dataset != "MNIST": # a mirrored digit is not a valid digit
        augmentations.append(transforms.RandomHorizontalFlip())
    augmented_dataset = dataset_class(root=args.data_root, train=True,
                                      transform=transforms.Compose([*augmentations, transform]))
    # Same training images as in the split above, but with augmentation
    train_dataset = dataloader.Subset(augmented_dataset, train_dataset.indices)

# Prepare the data in batches for training, validation and testing
train_loader = dataloader.DataLoader(dataset=train_dataset, 
                                   batch_size=args.batch_size, shuffle=True)

val_loader = dataloader.DataLoader(dataset=val_dataset,
                                 batch_size=args.batch_size, shuffle=False)

test_loader = dataloader.DataLoader(dataset=test_dataset,
                                  batch_size=args.batch_size, shuffle=False)

#%%
# Look at the data before training: 5 random training images of every class
show_samples(train_dataset.dataset, train_dataset.indices,
             save_path=f"figures/{run_name}_samples.png", seed=args.seed, show=show_plots)

#%%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VisionTransformer(args.embed_dim, args.patch_size, NUM_PATCHES, args.heads,
                          args.layers, args.mlp_nodes, NUM_CLASSES,
                          IN_CHANNELS).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.weight_decay)
criterion = nn.CrossEntropyLoss().to(device)

# Learning rate: linear warmup, then cosine decay (updated after every batch)
total_steps = args.epochs * len(train_loader)
warmup_steps = max(1, int(args.warmup_fraction * total_steps)) # the scheduler needs at least 1
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01,
                                          total_iters=warmup_steps),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                   T_max=total_steps - warmup_steps)],
    milestones=[warmup_steps])
print(device)

#%%
# Train ViT
best_val_accuracy = 0.0
epochs_without_improvement = 0
for epoch in range(args.epochs):
    train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion,
                                                 optimizer, scheduler, device)
    print(f"Epoch [{epoch+1}/{args.epochs}]")
    print(f"Training loss of ViT = {train_loss}")    
    print(f"Training Accuracy of ViT = {train_accuracy}")
    
    # ---------------Model Evaluation-------------
    
    val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
    print(f"validation loss of ViT = {val_loss}")
    print(f"validation Accuracy of ViT = {val_accuracy}")
    
    if val_accuracy > best_val_accuracy:
        
         best_val_accuracy = val_accuracy
         epochs_without_improvement = 0

         torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_accuracy": val_accuracy,
            "args": vars(args), # the settings used for this run
            "mean": MEAN, # new images must be normalized the same way
            "std": STD,
        }, args.checkpoint)
    else:
        epochs_without_improvement += 1
        # Early stopping (patience 0 = off)
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs")
            break

print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
# %%
# Final test: use the test set only once, with the best saved model
checkpoint = torch.load(args.checkpoint, map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])
test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
print(f"Test loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")

# %%
# Look at the predictions of the trained model: 5 random test images of every class
show_predictions(model, test_dataset, device,
                 save_path=f"figures/{run_name}_predictions.png", seed=args.seed, show=show_plots)
# %%

