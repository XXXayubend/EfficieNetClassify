import torch
from torchvision import transforms
from torch.utils.data import DataLoader
import os
from data_preprocessing import create_balanced_splits, ArchitectureDataset, compute_stats

def calculate_dataset_stats():
    """Calcule les statistiques mean/std sur le train set"""
    print("Calcul des statistiques mean/std sur le train set...")
    
    # Charger le train set
    data_dir = "../outputs_2"
    (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = create_balanced_splits(data_dir)
    
    # Transform temporaire pour calculer les stats
    temp_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor()
    ])
    
    # Créer le dataset temporaire
    temp_dataset = ArchitectureDataset(train_images, train_labels, temp_transform)
    
    # Calculer mean et std
    mean, std = compute_stats(temp_dataset)
    
    print(f"\nRésultats:")
    print(f"Mean: {mean}")
    print(f"Std: {std}")
    
    # Afficher le format pour config.yaml
    print(f"\nPour config.yaml:")
    print(f"mean: {mean}")
    print(f"std: {std}")
    
    return mean, std

if __name__ == "__main__":
    calculate_dataset_stats() 