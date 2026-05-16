# ============================================================
# HISTOPATHOLOGICAL IMAGE ANALYSIS FOR CRC GRADING
# FULL IMPLEMENTATION
# ============================================================

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import os
import cv2
import math
import random
import numpy as np
import pandas as pd
from PIL import Image
from glob import glob

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as transforms
import torchvision.models as models

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

import timm
from tqdm import tqdm

# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# DATASET PATH
# ============================================================

dataset_path = "/content/CRC-HGD"

# ============================================================
# PARAMETERS
# ============================================================

IMAGE_SIZE = 512
BATCH_SIZE = 4
EPOCHS = 50
NUM_CLASSES = 3
LEARNING_RATE = 1e-4

# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def stain_normalization(image):

    image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(image)

    l = cv2.equalizeHist(l)

    normalized = cv2.merge((l, a, b))
    normalized = cv2.cvtColor(normalized, cv2.COLOR_LAB2BGR)

    return normalized


def artifact_removal(image):

    filtered = cv2.medianBlur(image, 3)

    return filtered


def contrast_enhancement(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0,
                            tileGridSize=(8, 8))

    cl = clahe.apply(l)

    enhanced = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    return enhanced


# ============================================================
# DATA AUGMENTATION
# ============================================================

transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomVerticalFlip(),

    transforms.RandomRotation(30),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

])

# ============================================================
# CUSTOM DATASET
# ============================================================

class CRCDataset(Dataset):

    def __init__(self, image_paths, labels):

        self.image_paths = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        img_path = self.image_paths[idx]

        image = cv2.imread(img_path)

        image = stain_normalization(image)

        image = artifact_removal(image)

        image = contrast_enhancement(image)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(image)

        image = transform(image)

        label = self.labels[idx]

        return image, label

# ============================================================
# LOAD DATA
# ============================================================

grade1 = glob(os.path.join(dataset_path, "Grade_I", "*"))
grade2 = glob(os.path.join(dataset_path, "Grade_II", "*"))
grade3 = glob(os.path.join(dataset_path, "Grade_III", "*"))

image_paths = grade1 + grade2 + grade3

labels = ([0] * len(grade1) +
          [1] * len(grade2) +
          [2] * len(grade3))

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

train_paths, test_paths, train_labels, test_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

train_dataset = CRCDataset(train_paths, train_labels)
test_dataset = CRCDataset(test_paths, test_labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ============================================================
# DINOv3 FEATURE EXTRACTOR
# ============================================================

class DINOv3FeatureExtractor(nn.Module):

    def __init__(self):

        super(DINOv3FeatureExtractor, self).__init__()

        self.backbone = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=0
        )

    def forward(self, x):

        features = self.backbone(x)

        return features

# ============================================================
# HGD-FORMER BLOCK
# ============================================================

class HGDFormerBlock(nn.Module):

    def __init__(self, embed_dim=768):

        super(HGDFormerBlock, self).__init__()

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            batch_first=True
        )

        self.dynamic_conv = nn.Conv1d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1
        )

        self.transformer = nn.TransformerEncoder(

            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=8,
                batch_first=True
            ),

            num_layers=2
        )

    def forward(self, x):

        x = x.unsqueeze(1)

        attn_output, _ = self.multihead_attn(x, x, x)

        conv_input = attn_output.transpose(1, 2)

        conv_output = self.dynamic_conv(conv_input)

        conv_output = conv_output.transpose(1, 2)

        transformer_output = self.transformer(conv_output)

        output = transformer_output.squeeze(1)

        return output

# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

class GraphConstruction(nn.Module):

    def __init__(self):

        super(GraphConstruction, self).__init__()

    def forward(self, features):

        similarity = torch.matmul(
            features,
            features.T
        )

        adjacency = F.softmax(similarity, dim=-1)

        return adjacency

# ============================================================
# AHGT MODULE
# ============================================================

class AHGT(nn.Module):

    def __init__(self, embed_dim=768):

        super(AHGT, self).__init__()

        self.gat = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            batch_first=True
        )

        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        x = x.unsqueeze(1)

        out, _ = self.gat(x, x, x)

        out = self.fc(out)

        out = out.squeeze(1)

        return out

# ============================================================
# UGGRN MODULE
# ============================================================

class UGGRN(nn.Module):

    def __init__(self, embed_dim=768):

        super(UGGRN, self).__init__()

        self.dropout = nn.Dropout(0.5)

        self.fc1 = nn.Linear(embed_dim, 256)

        self.fc2 = nn.Linear(256, NUM_CLASSES)

    def forward(self, x):

        x = self.dropout(x)

        x = F.relu(self.fc1(x))

        x = self.dropout(x)

        logits = self.fc2(x)

        return logits

# ============================================================
# COMPLETE MODEL
# ============================================================

class CRCGradingModel(nn.Module):

    def __init__(self):

        super(CRCGradingModel, self).__init__()

        self.dino = DINOv3FeatureExtractor()

        self.hgdformer = HGDFormerBlock()

        self.graph = GraphConstruction()

        self.ahgt = AHGT()

        self.uggrn = UGGRN()

    def forward(self, x):

        features = self.dino(x)

        features = self.hgdformer(features)

        adjacency = self.graph(features)

        graph_features = torch.matmul(adjacency, features)

        ahgt_features = self.ahgt(graph_features)

        output = self.uggrn(ahgt_features)

        return output

# ============================================================
# INITIALIZE MODEL
# ============================================================

model = CRCGradingModel().to(device)

# ============================================================
# LOSS & OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ============================================================
# TRAINING
# ============================================================

train_acc_history = []
train_loss_history = []

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    loop = tqdm(train_loader)

    for images, labels in loop:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    epoch_acc = 100 * correct / total
    epoch_loss = running_loss / len(train_loader)

    train_acc_history.append(epoch_acc)
    train_loss_history.append(epoch_loss)

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Loss: {epoch_loss:.4f} "
          f"Accuracy: {epoch_acc:.2f}%")

# ============================================================
# TESTING
# ============================================================

model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

print("\nAccuracy :", accuracy * 100)

print("\nClassification Report\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=[
        "Grade I",
        "Grade II",
        "Grade III"
    ]
))

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix\n")
print(cm)

# ============================================================
# SAVE MODEL
# ============================================================

torch.save(
    model.state_dict(),
    "CRC_Grading_Model.pth"
)

print("\nMODEL SAVED SUCCESSFULLY")