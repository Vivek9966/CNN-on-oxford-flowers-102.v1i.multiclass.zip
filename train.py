import pandas as pd
import torch
from sklearn.model_selection import train_test_split
import  torch.nn as nn
from torch.utils.data import DataLoader , Dataset
from torchvision import transforms
import  torch.optim as optim
import  matplotlib.pyplot as plt
import numpy as np
import os
from model import Multiclass_dataclass, CNN
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])
def train_model(model,train_loader,val_loader,criteria , optimizer,device=device , epochs = 5000):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criteria(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        epoch_loss = running_loss / len(train_loader.dataset)
        train_accuracy = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%")
        val_acc,val_loss = validate_model(model, val_loader, criteria, device)
        print(f"Validation Accuracy: {val_acc:.2f}%, Validation Loss: {val_loss:.4f}")
def validate_model(model, loader, criterion, device=device):
    model.eval()
    total = 0
    correct = 0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    avg_loss = val_loss / len(loader)
    return accuracy, avg_loss

model = CNN(input_height=224, input_width=224, input_channels=3, kernel_num=64, kernel_size=3,num_classes=102 , padding=1)

train_dataset = Multiclass_dataclass(
    csv_file='train/_classes.csv',
    img_dir='train',
    transform=transform
)

val_dataset =  Multiclass_dataclass(
    csv_file='valid/_classes.csv',
    img_dir='valid',
    transform= transform
)

test_dataset =  Multiclass_dataclass(
    csv_file='test/_classes.csv',
    img_dir='test',
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
train_model(model, train_loader, val_loader, nn.CrossEntropyLoss(), optim.SGD(model.parameters(), lr=0.001,momentum=0.9,weight_decay=1e-4)   , device,)
