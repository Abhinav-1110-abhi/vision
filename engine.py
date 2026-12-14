# Training and evaluation functions

import torch


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    """Train the model for one epoch. Returns the average loss and the accuracy (%)."""
    model.train()
    total_loss = 0.0
    total_images = 0
    correct_images = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step() # the learning rate is updated after every batch

        total_loss += loss.item() * images.size(0)
        correct_images += (torch.argmax(outputs, dim=1) == labels).sum().item()
        total_images += images.size(0)

    return total_loss/total_images, correct_images/total_images*100


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate the model without training it. Returns the average loss and the accuracy (%)."""
    model.eval()
    total_loss = 0.0
    total_images = 0
    correct_images = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)

        total_loss += criterion(outputs, labels).item() * images.size(0)
        correct_images += (torch.argmax(outputs, dim=1) == labels).sum().item()
        total_images += images.size(0)

    return total_loss/total_images, correct_images/total_images*100
