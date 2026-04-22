import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score

from src.training.dataset import DeepfakeDataset
from src.training.model import CustomDeepfakeModel

def train_model(model_type, data_dir, epochs, batch_size, lr):
    print(f"--- Starting Training for Model: {model_type.upper()} ---")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'valid')
    
    if not os.path.exists(train_dir):
        print(f"Error: Training directory not found at {train_dir}")
        return
        
    train_dataset = DeepfakeDataset(train_dir, model_type=model_type, is_train=True)
    val_dataset = DeepfakeDataset(val_dir, model_type=model_type, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Loaded {len(train_dataset)} training samples.")
    print(f"Loaded {len(val_dataset)} validation samples.")
    
    model = CustomDeepfakeModel(model_type=model_type).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_auc = 0.0
    model_name = 'A' if model_type == 'fast' else 'B'
    model_save_path = f"model_{model_name}.pth"
    backbone = 'tf_efficientnet_b0' if model_type == 'fast' else 'tf_efficientnet_b2'
    img_size = 128 if model_type == 'fast' else 224
    
    # Training Loop
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device).float()

            optimizer.zero_grad()
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation Loop
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device).float()

                outputs = model(images).squeeze(1)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                probs = torch.sigmoid(outputs)
                all_preds.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)

        val_preds_binary = [1 if p >= 0.5 else 0 for p in all_preds]
        val_acc = accuracy_score(all_labels, val_preds_binary)

        try:
            val_auc = roc_auc_score(all_labels, all_preds)
        except ValueError:
            val_auc = 0.0

        print(f"Epoch [{epoch+1}/{epochs}] | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"Val AUC: {val_auc:.4f}")

        # Save Best Model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), model_save_path)
            print(f" -> Checkpoint saved! ({model_save_path})")

    print(f"\nTraining Complete! Best Val AUC: {best_val_auc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom models for Deepfake MVP")
    parser.add_argument('--model_type', type=str, required=True, choices=['fast', 'strong'])
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)    
    args = parser.parse_args()
    train_model(args.model_type, args.data_dir, args.epochs, args.batch_size, args.lr)
