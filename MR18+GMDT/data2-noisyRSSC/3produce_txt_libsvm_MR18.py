import os
import argparse
import random
import cv2
import numpy as np
from sklearn.metrics import precision_score, recall_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
from torchvision import transforms
from torchvision.models.resnet import ResNet18_Weights
from tqdm import tqdm


# 解析命令行参数
def parse_arguments():
    parser = argparse.ArgumentParser(description='Train CNN model on dataset')
    parser.add_argument('name', type=str, help='Name of the dataset (e.g., UCM)')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--img_size', type=int, nargs=2, default=[224, 224], help='Image size (height width)')
    return parser.parse_args()


# 获取参数
args = parse_arguments()
name = args.name

# Dataset path
dataset_path = f"./{name}"
# LibSVM file paths
libsvm_train_file = f"z_txt_dat_MR18/dat_{name}_cnn_train.libsvm"
libsvm_val_file = f"z_txt_dat_MR18/dat_{name}_cnn_val.libsvm"
libsvm_test_file = f"z_txt_dat_MR18/dat_{name}_cnn_test.libsvm"
# Image size
img_size = tuple(args.img_size)
# Batch size
batch_size = args.batch_size
# Number of epochs
epochs = args.epochs
# Learning rate
learning_rate = args.lr

# Set global random seed
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print(f"Configuration:")
print(f"  Dataset: {name}")
print(f"  Dataset path: {dataset_path}")
print(f"  Image size: {img_size}")
print(f"  Batch size: {batch_size}")
print(f"  Epochs: {epochs}")
print(f"  Learning rate: {learning_rate}")


# Custom dataset class with sample index information
class CustomDataset(Dataset):
    def __init__(self, data, labels, indices, transform=None):
        self.data = data
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        label = self.labels[idx]
        index = self.indices[idx]
        if self.transform:
            img = self.transform(img)
        return img, label, index


# Load data and preprocess, record sample indices
def load_and_preprocess_data():
    data = []
    labels = []
    indices = []
    class_directories = os.listdir(dataset_path)
    label_encoder = LabelEncoder()
    label_encoder.fit(class_directories)

    global_image_counter = 0

    for class_dir in tqdm(class_directories, desc="Loading classes"):
        class_path = os.path.join(dataset_path, class_dir)
        # Get all image files in the folder and sort them
        image_files = sorted(
            [f for f in os.listdir(class_path) if
             f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tif'))],
            key=lambda x: int(os.path.splitext(x)[0])
        )

        for img_name in tqdm(image_files, desc=f"Loading images from {class_dir}", leave=False):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, img_size)
                data.append(img)
                labels.append(class_dir)

                # Extract image index from filename
                try:
                    img_index = int(os.path.splitext(img_name)[0])
                except ValueError:
                    img_index = global_image_counter
                    global_image_counter += 1

                indices.append(img_index)

    data = np.array(data)
    labels = label_encoder.transform(labels)
    indices = np.array(indices)
    return data, labels, indices


# Use ResNet as feature extractor
def build_resnet_feature_extractor(num_classes):
    resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    # Remove the final fully connected layer
    modules = list(resnet.children())[:-1]
    feature_extractor = nn.Sequential(*modules)
    # Add a flatten layer and a fully connected layer with output dimension 32
    feature_extractor.add_module('flatten', nn.Flatten())
    feature_extractor.add_module('fc1', nn.Linear(resnet.fc.in_features, 32))
    # Add final classification layer
    classifier = nn.Linear(32, num_classes)
    return feature_extractor, classifier


# Train model with validation
def train_model_with_validation(feature_extractor, classifier, train_loader, val_loader, device):
    feature_extractor = feature_extractor.to(device)
    classifier = classifier.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(list(feature_extractor.parameters()) + list(classifier.parameters()), lr=learning_rate)

    best_val_accuracy = 0.0
    best_model_state = None

    for epoch in range(epochs):
        # Training phase
        feature_extractor.train()
        classifier.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} - Training"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            features = feature_extractor(images)
            outputs = classifier(features)
            loss = criterion(outputs, labels.long())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct / total

        # Validation phase
        val_accuracy = validate(feature_extractor, classifier, val_loader, device)

        print(
            f'Epoch {epoch + 1}, Loss: {epoch_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%, Val Accuracy: {val_accuracy:.2f}%')

        # Save best model based on validation accuracy
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_state = {
                'feature_extractor': feature_extractor.state_dict(),
                'classifier': classifier.state_dict()
            }
            print(f'  New best model saved with validation accuracy: {val_accuracy:.2f}%')

    # Load best model
    if best_model_state is not None:
        feature_extractor.load_state_dict(best_model_state['feature_extractor'])
        classifier.load_state_dict(best_model_state['classifier'])
        print(f'Loaded best model with validation accuracy: {best_val_accuracy:.2f}%')

    return best_val_accuracy


def validate(feature_extractor, classifier, val_loader, device):
    feature_extractor.eval()
    classifier.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels, _ in val_loader:
            images, labels = images.to(device), labels.to(device)
            features = feature_extractor(images)
            outputs = classifier(features)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    return accuracy


# Extract features using feature extractor and save corresponding sample indices
def extract_features(feature_extractor, data, indices):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    features = []
    sample_indices = []

    for img, index in tqdm(zip(data, indices), desc="Extracting features", total=len(data)):
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = feature_extractor(img_tensor)
            output = output.cpu().numpy()
            features.append(output)
            sample_indices.append(index)

    features = np.array(features).reshape(len(data), -1)
    sample_indices = np.array(sample_indices)
    return features, sample_indices


# Convert data to LibSVM format and save
def convert_to_libsvm(features, labels, output_file):
    with open(output_file, 'w') as f:
        for label, feat in tqdm(zip(labels, features),
                                desc=f"Converting to LibSVM format ({os.path.basename(output_file)})",
                                total=len(labels)):
            line = f"{label}"
            for idx, val in enumerate(feat, start=1):
                line += f" {idx}:{val:.6f}"
            f.write(line + "\n")


def predict_labels(feature_extractor, classifier, X_test, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor = feature_extractor.to(device)
    classifier = classifier.to(device)
    feature_extractor.eval()
    classifier.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    predicted_labels = []
    with torch.no_grad():
        for img in X_test:
            img_tensor = transform(img).unsqueeze(0).to(device)
            features = feature_extractor(img_tensor)
            outputs = classifier(features)
            _, pred = torch.max(outputs.data, 1)
            predicted_labels.append(pred.item())

    return predicted_labels


def evaluate_and_save(predicted_labels, y_test, indices_test, name, val_accuracy):
    test_accuracy = accuracy_score(y_test, predicted_labels)
    precision = precision_score(y_test, predicted_labels, average='macro')
    recall = recall_score(y_test, predicted_labels, average='macro')
    classes, class_counts = np.unique(y_test, return_counts=True)
    recall_per_class = recall_score(y_test, predicted_labels, average=None)
    F1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    with open(f"z_txt_dat_MR18/prediction_result_{name}.txt", 'w') as f:
        f.write(f"Best validation accuracy: {val_accuracy:.2f}%\n")
        f.write(f"Testing accuracy: {test_accuracy:.4f}\n")
        f.write(f"Macro Precision: {precision:.4f}\n")
        f.write(f"Macro Recall: {recall:.4f}\n")
        f.write(f"Count per class: {class_counts}\n")
        f.write(f"Recall per class: {recall_per_class}\n")
        f.write(f"Macro F1 Score: {F1:.4f}\n\n")

        f.write("Index,True Label,Predicted Label\n")
        for index, true_label, pred_label in zip(indices_test, y_test, predicted_labels):
            f.write(f"{index},{true_label},{pred_label}\n")

    print(f"Saved prediction results to prediction_result_{name}.txt")


def main():
    # Load data and get sample indices
    data, labels, indices = load_and_preprocess_data()

    # First split: separate test set (20%), remaining for training and validation (80%)
    X_temp, X_test, y_temp, y_test, indices_temp, indices_test = train_test_split(
        data, labels, indices, test_size=0.2, random_state=42, stratify=labels)

    # Second split: split remaining data into training (7/8 of 80% = 70% of total) and validation (1/8 of 80% = 10% of total)
    # Using stratified sampling to maintain class distribution
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=42)  # 0.125 = 1/8 of remaining data

    for train_idx, val_idx in sss.split(X_temp, y_temp):
        X_train = X_temp[train_idx]
        y_train = y_temp[train_idx]
        indices_train = indices_temp[train_idx]

        X_val = X_temp[val_idx]
        y_val = y_temp[val_idx]
        indices_val = indices_temp[val_idx]

    print(f"\nDataset split summary:")
    print(f"  Training set size: {len(X_train)} ({len(X_train) / len(data) * 100:.1f}%)")
    print(f"  Validation set size: {len(X_val)} ({len(X_val) / len(data) * 100:.1f}%)")
    print(f"  Test set size: {len(X_test)} ({len(X_test) / len(data) * 100:.1f}%)")

    # Print class distribution for verification
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    unique_val, counts_val = np.unique(y_val, return_counts=True)
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    print(f"\nClass distribution:")
    print(f"  Train: {dict(zip(unique_train, counts_train))}")
    print(f"  Validation: {dict(zip(unique_val, counts_val))}")
    print(f"  Test: {dict(zip(unique_test, counts_test))}")

    num_classes = len(np.unique(labels))
    feature_extractor, classifier = build_resnet_feature_extractor(num_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # Create datasets and data loaders
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = CustomDataset(X_train, y_train, indices_train, transform=transform)
    val_dataset = CustomDataset(X_val, y_val, indices_val, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Train model with validation
    val_accuracy = train_model_with_validation(feature_extractor, classifier, train_loader, val_loader, device)

    # Extract features for all splits
    train_features, train_indices = extract_features(feature_extractor, X_train, indices_train)
    val_features, val_indices = extract_features(feature_extractor, X_val, indices_val)
    test_features, test_indices = extract_features(feature_extractor, X_test, indices_test)

    # Save prediction results with index information
    predicted_labels = predict_labels(feature_extractor, classifier, X_test)
    evaluate_and_save(predicted_labels, y_test, test_indices, name, val_accuracy)

    # Save three separate LibSVM files
    convert_to_libsvm(train_features, y_train, libsvm_train_file)
    convert_to_libsvm(val_features, y_val, libsvm_val_file)
    convert_to_libsvm(test_features, y_test, libsvm_test_file)

    print(f"\nSaved LibSVM files:")
    print(f"  Train: {libsvm_train_file}")
    print(f"  Validation: {libsvm_val_file}")
    print(f"  Test: {libsvm_test_file}")


if __name__ == "__main__":
    main()