import torch
import torch.nn as nn
from torchvision import transforms
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR
import time
import numpy as np
import random
from sklearn.metrics import classification_report
from data_preprocessing import create_balanced_splits, ArchitectureDataset, get_transforms, compute_stats
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import os
import sys
import yaml
import json

def set_seed(seed=42):
    """Fix all random seeds for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True  # Meilleure performance

def load_config(config_path='config.yaml'):
    """Load configuration"""
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"Error loading config: {e}")
        sys.exit(1)

def load_datasets(data_dir='../outputs_2'):
    """Load and preprocess datasets"""
    try:
        (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = create_balanced_splits(data_dir)
        
        # Compute normalization stats
        temp_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor()
        ])
        temp_dataset = ArchitectureDataset(train_images, train_labels, temp_transform)
        mean, std = compute_stats(temp_dataset)
        
        # Get final transforms
        train_transform, val_transform = get_transforms(mean=mean, std=std)
        
        # Create datasets
        train_dataset = ArchitectureDataset(train_images, train_labels, train_transform)
        val_dataset = ArchitectureDataset(val_images, val_labels, val_transform)
        test_dataset = ArchitectureDataset(test_images, test_labels, val_transform)
        
        class_names = [
            'AmericanFoursquareArchitecture',
            'ArtArchitecture',
            'ByzantineArchitecture',
            'GothicArchitecture',
            'InternationalStyle'
        ]
        
        return train_dataset, val_dataset, test_dataset, class_names
    except Exception as e:
        print(f"Error loading datasets: {e}")
        sys.exit(1)

def create_model(num_classes=5, device='cuda'):
    """Create and initialize EfficientNet model"""
    try:
        # Load pre-trained model
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)
        
        # Freeze only the first few layers, keep later layers trainable
        for name, param in model.named_parameters():
            if 'features.0' in name or 'features.1' in name or 'features.2' in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
            
        # Replace classifier with a more sophisticated one
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
        return model.to(device)
    except Exception as e:
        print(f"Error creating model: {e}")
        sys.exit(1)

def train_model(model, dataloaders, criterion, optimizer, scheduler, num_epochs=25, device='cuda', checkpoint_dir='checkpoints_1'):
    """Simplified training loop"""
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        model.train()
        train_loss = 0.0
        train_correct = 0
        total = 0
        
        for inputs, labels in dataloaders['train']:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, predicted = outputs.max(1)
            train_loss += loss.item() * inputs.size(0)
            train_correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
        
        train_loss = train_loss / total
        train_acc = train_correct / total
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in dataloaders['val']:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                _, predicted = outputs.max(1)
                val_loss += loss.item() * inputs.size(0)
                val_correct += predicted.eq(labels).sum().item()
                val_total += labels.size(0)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}')
        print(f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')
        
        scheduler.step(val_loss)
        
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'epoch_{epoch+1}.pth'))
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best_model.pth'))
            print(f'New best model saved with accuracy: {best_acc:.4f}')
            print("\nClassification Report:")
            print(classification_report(all_labels, all_preds))
    
    print(f'Training complete. Best validation accuracy: {best_acc:.4f}')
    return model, history

def evaluate_model(model, dataloader, device, class_names):
    """Simple model evaluation"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    print("\nTest Set Evaluation:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

def save_results(history, save_dir='results'):
    """Save training results"""
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'history_training.json'), 'w') as f:
        json.dump(history, f)
    import csv
    csv_path = os.path.join(save_dir, 'training_history.csv')
    epochs = len(history['train_loss'])
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc'])
        for i in range(epochs):
            writer.writerow([
                i+1,
                history['train_loss'][i],
                history['train_acc'][i],
                history['val_loss'][i],
                history['val_acc'][i]
            ])

def main():
    """Main function - simplified version"""
    set_seed()
    config = load_config()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        train_dataset, val_dataset, test_dataset, class_names = load_datasets(config['data']['data_dir'])
        batch_size = int(config['training']['batch_size'])
        dataloaders = {
            'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4),
            'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
            'test': DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        }
        model = create_model(num_classes=int(config['model']['num_classes']), device=device)
        criterion = nn.CrossEntropyLoss()
        
        feature_params = []
        classifier_params = []
        for name, param in model.named_parameters():
            if 'classifier' in name:
                classifier_params.append(param)
            else:
                feature_params.append(param)
        
        optimizer = optim.AdamW([
            {'params': feature_params, 'lr': float(config['optimizer']['lr_features'])},
            {'params': classifier_params, 'lr': float(config['optimizer']['lr_classifier'])}
        ], weight_decay=float(config['optimizer']['weight_decay']))
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            factor=float(config['scheduler']['factor']), 
            patience=int(config['scheduler']['patience']), 
            min_lr=float(config['scheduler']['min_lr'])
        )
        model, history = train_model(
            model,
            dataloaders,
            criterion,
            optimizer,
            scheduler,
            num_epochs=int(config['training']['num_epochs']),
            device=device,
            checkpoint_dir=config['training']['checkpoint_dir']
        )
        save_results(history, save_dir=config['training']['save_dir'])

        print("\nFinal Test Set Evaluation:")
        model.load_state_dict(torch.load(os.path.join(config['training']['checkpoint_dir'], 'best_model.pth')))
        evaluate_model(model, dataloaders['test'], device, class_names)
        
    except Exception as e:
        print(f"Error in main execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
    print("Training and evaluation completed successfully!")

if __name__ == '__main__':
    main()