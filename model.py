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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from PIL import Image


class Multiclass_dataclass(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.csv_file = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.feature_name = self.csv_file.columns[0]

    def __len__(self):  # return the length of the trainnig dat (in this case == len 0f csv _file)
        return len(self.csv_file)

    def __getitem__(self, idx):  # how do model get hold of this data ( data_img + label)
        row = self.csv_file.iloc[idx]
        img_name = row[self.feature_name]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        label = row[1:].astype("int").argmax()
        if self.transform:
            image = self.transform(image)

        return image, label


class CNN(nn.Module):
    def __init__(self, input_height, input_width, input_channels, kernel_num, kernel_size, num_classes, stride=1,
                 padding=0):
        super(CNN, self).__init__()
        self.input_height = input_height
        self.input_width = input_width
        self.feature = nn.Sequential(nn.Conv2d(input_channels, kernel_num, kernel_size, stride, padding), nn.SiLU(),
                                     nn.BatchNorm2d(kernel_num),
                                     nn.MaxPool2d(kernel_size=2, stride=2),
                                     nn.Conv2d(kernel_num, kernel_num * 2, kernel_size, stride, padding), nn.SiLU(),
                                     nn.BatchNorm2d(kernel_num * 2),
                                     nn.MaxPool2d(kernel_size=2, stride=2),
                                     nn.Conv2d(kernel_num * 2, kernel_num * 3, kernel_size, stride, padding), nn.SiLU(),
                                     nn.BatchNorm2d(kernel_num * 3),
                                     nn.MaxPool2d(kernel_size=2, stride=2)
                                     )
        self._flattened_layer = self._get_flattened_size(input_channels, input_height, input_width)

        self.full_connection = nn.Sequential(nn.Flatten(),
                                             nn.Linear(self._flattened_layer, 1024), nn.SiLU(), nn.BatchNorm1d(1024),
                                             nn.Dropout(0.5),
                                             nn.Linear(1024, 1024), nn.SiLU(), nn.BatchNorm1d(1024), nn.Dropout(0.5),
                                             nn.Linear(1024, 512), nn.SiLU(), nn.BatchNorm1d(512), nn.Dropout(0.5),
                                             nn.Linear(512, num_classes))

    def _get_flattened_size(self, input_channels, input_height, input_width):
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, input_height, input_width)
            output = self.feature(dummy_input)
            return output.numel()

    def forward(self, x):
        self.feature_out = self.feature(x)
        self.fc = self.full_connection(self.feature_out)
        return self.fc






