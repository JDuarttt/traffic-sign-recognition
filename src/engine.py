import random
import numpy as np
import torch
import matplotlib.pyplot as plt

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    avg_loss = 0
    accuracy = 0
    n = 0
    model.train()
    for batch, label in loader:
        n += batch.size(0)
        batch = batch.to(device)
        label = label.to(device)
        y_pred = model(batch)
        pred = y_pred.argmax(dim=1)
        accuracy += (pred == label).sum().item()
        loss = loss_fn(y_pred, label)
        avg_loss += loss.item() * batch.size(0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    avg_loss = avg_loss/(n)
    accuracy = accuracy/(n)
    return avg_loss, accuracy

def evaluate(model, loader, loss_fn, device):
    model.eval()
    with torch.inference_mode():
        loss = 0
        accuracy = 0
        n = 0
        for batch, label in loader:
            n += batch.size(0)
            batch = batch.to(device)
            label = label.to(device)
            y_pred = model(batch)
            pred = y_pred.argmax(dim=1)
            accuracy += (pred == label).sum().item()
            loss += loss_fn(y_pred, label).item() * batch.size(0)
        loss = loss/(n)
        accuracy = accuracy/(n)
        return loss, accuracy

def fit(model, train_loader, val_loader, loss_fn, optimizer, epochs, device, verbose = True):
    train_history = []
    val_history = []
    train_acc_history = []
    val_acc_history = []
    model.to(device)
    for i in range(1, epochs+1):

        train_loss, train_accuracy = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn, device)

        train_history.append(train_loss)
        val_history.append(val_loss)
        train_acc_history.append(train_accuracy)
        val_acc_history.append(val_accuracy)
                
        if verbose and (i%5 == 0 or i == epochs or i == 1):
            print(f"Epoch: {i}")
            print(f"Training cost: {train_history[i-1]}   Validation cost: {val_history[i-1]}")
            print(f"Training accuracy: {round(train_acc_history[i-1]*100,2)}%   Validation accuracy: {round(val_acc_history[i-1]*100,2)}%")
            print()
    return train_history, val_history, train_acc_history, val_acc_history

def plot_histories(train_history, val_history, train_acc_history, val_acc_history):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1,len(train_history)+1), train_history, label='Training error')
    plt.plot(range(1,len(val_history)+1), val_history, label='Validation error')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Error over time')
    plt.legend()
    plt.figure(figsize=(8, 5))
    plt.plot(range(1,len(train_acc_history)+1), train_acc_history, label='Training accuracy')
    plt.plot(range(1,len(val_acc_history)+1), val_acc_history, label='Validation accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy over time')
    plt.legend()
    plt.show()

def predict(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels)
        y_preds = torch.cat(all_preds).numpy()
        y_labels = torch.cat(all_labels).numpy()
    return y_preds, y_labels
