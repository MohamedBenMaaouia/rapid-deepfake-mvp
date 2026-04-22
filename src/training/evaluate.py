import os
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix, f1_score

from src.training.dataset import DeepfakeDataset
from src.training.model import CustomDeepfakeModel

def evaluate_model(model_type, model_path, test_dir, batch_size=32):
    print(f"--- Evaluating Model: {model_type.upper()} ---")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(test_dir):
        print(f"Error: Test directory not found at {test_dir}")
        return
        
    test_dataset = DeepfakeDataset(test_dir, model_type=model_type, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Loaded {len(test_dataset)} testing samples.")
    
    model = CustomDeepfakeModel(model_type=model_type)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"Error: Checkpoint {model_path} not found.")
        return
        
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device).float()
            
            outputs = model(images).squeeze(1)
            probs = torch.sigmoid(outputs)
            
            all_preds.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    preds_binary = [1 if p >= 0.5 else 0 for p in all_preds]
    
    acc = accuracy_score(all_labels, preds_binary)
    prec = precision_score(all_labels, preds_binary, zero_division=0)
    rec = recall_score(all_labels, preds_binary, zero_division=0)
    f1 = f1_score(all_labels, preds_binary, zero_division=0)
    
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except ValueError:
        auc = 0.0
        
    cm = confusion_matrix(all_labels, preds_binary)

    print("\n--- RESULTS ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC:       {auc:.4f}")
    print(f"Confusion Matrix: \n{cm}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate custom MVP models")
    parser.add_argument('--model_type', type=str, required=True, choices=['fast', 'strong'])
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--test_dir', type=str, required=True)
    
    args = parser.parse_args()
    evaluate_model(args.model_type, args.model_path, args.test_dir)
