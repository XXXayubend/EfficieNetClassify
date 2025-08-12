import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
import os
import sys
from sklearn.metrics import (classification_report, confusion_matrix,
                            precision_score, recall_score, f1_score,
                            accuracy_score)
from data_preprocessing import ArchitectureDataset, get_transforms, create_balanced_splits
import yaml
from efficienet_model import OptimizedEfficientNetArch
import argparse

def load_config(config_path='config.yaml'):
    """Charge la configuration avec valeurs par défaut"""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    config.setdefault('data', {})
    config['data'].setdefault('mean', [0.485, 0.456, 0.406])
    config['data'].setdefault('std', [0.229, 0.224, 0.225])
    config.setdefault('training', {})
    config['training'].setdefault('batch_size', 32)
    config['data'].setdefault('num_workers', 4)
    config.setdefault('model', {})
    config['model'].setdefault('num_classes', 5)
    
    return config

def load_model(model_path, config, device='cuda'):
    """Charge le modèle pré-entraîné avec gestion de la structure"""
    model = OptimizedEfficientNetArch(num_classes=config['model']['num_classes'])
    
    # Charger les poids
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    
    # Adapter les clés si nécessaire
    model_state_dict = model.state_dict()
    adapted_state_dict = {}
    
    for key, value in checkpoint.items():
        # Si la clé commence par 'base_model.', la garder
        if key.startswith('base_model.'):
            adapted_state_dict[key] = value
        # Sinon, ajouter le préfixe 'base_model.' si la clé existe dans le modèle
        else:
            new_key = f'base_model.{key}'
            if new_key in model_state_dict:
                adapted_state_dict[new_key] = value
            else:
                # Essayer avec la clé originale
                if key in model_state_dict:
                    adapted_state_dict[key] = value
    
    # Charger les poids adaptés
    model.load_state_dict(adapted_state_dict, strict=False)
    model = model.to(device)
    model.eval()
    return model

def evaluate_model(model, dataloader, device, class_names):
    """Évaluation complète du modèle"""
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return all_labels, all_preds, all_probs

def plot_training_history(history_path, save_dir):
    """1. Plot d'entraînement (accuracy et loss)"""
    try:
        with open(history_path) as f:
            history = json.load(f)
        
        plt.figure(figsize=(16, 8))
        
        # Courbe d'accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history['train_acc'], label='Entraînement', linewidth=2, color='blue', alpha=0.8)
        plt.plot(history['val_acc'], label='Validation', linewidth=2, color='red', alpha=0.8)
        plt.title("Évolution de l'Accuracy", pad=15, fontsize=14, fontweight='bold')
        plt.xlabel('Epochs', labelpad=10, fontsize=12)
        plt.ylabel('Accuracy', labelpad=10, fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(linestyle='--', alpha=0.5)
        plt.ylim(0, 1.1)
        
        # Ajouter les valeurs finales
        final_train_acc = history['train_acc'][-1]
        final_val_acc = history['val_acc'][-1]
        plt.text(0.02, 0.98, f'Train: {final_train_acc:.3f}\nVal: {final_val_acc:.3f}', 
                transform=plt.gca().transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Courbe de loss
        plt.subplot(1, 2, 2)
        plt.plot(history['train_loss'], label='Entraînement', linewidth=2, color='blue', alpha=0.8)
        plt.plot(history['val_loss'], label='Validation', linewidth=2, color='red', alpha=0.8)
        plt.title('Évolution de la Loss', pad=15, fontsize=14, fontweight='bold')
        plt.xlabel('Epochs', labelpad=10, fontsize=12)
        plt.ylabel('Loss', labelpad=10, fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(linestyle='--', alpha=0.5)
        
        # Ajouter les valeurs finales
        final_train_loss = history['train_loss'][-1]
        final_val_loss = history['val_loss'][-1]
        plt.text(0.02, 0.98, f'Train: {final_train_loss:.3f}\nVal: {final_val_loss:.3f}', 
                transform=plt.gca().transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '01_training_history.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 1. Plot d'entraînement sauvegardé: {os.path.join(save_dir, '01_training_history.png')}")
        
    except Exception as e:
        print(f"\n⚠️ Erreur lors du traitement de l'historique: {str(e)}")

def plot_metrics_by_class(labels, preds, class_names, save_dir):
    """Barres groupées : precision, recall, f1-score par classe (une seule figure)"""
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    df_report = pd.DataFrame(report).transpose().drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')

    precision_scores = [df_report.loc[cls, 'precision'] for cls in class_names]
    recall_scores = [df_report.loc[cls, 'recall'] for cls in class_names]
    f1_scores = [df_report.loc[cls, 'f1-score'] for cls in class_names]

    metrics_df = pd.DataFrame({
        'Precision': precision_scores,
        'Recall': recall_scores,
        'F1-Score': f1_scores
    }, index=class_names)

    plt.figure(figsize=(12, 7))
    ax = metrics_df.plot(kind='bar', width=0.8, ax=plt.gca())
    plt.title('Métriques par Classe', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Classes', fontsize=12, labelpad=10)
    plt.ylabel('Score', fontsize=12, labelpad=10)
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45, ha='right')
    plt.legend(fontsize=12, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Ajouter les valeurs sur les barres
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '02_metrics_by_class.png'), bbox_inches='tight', dpi=300)
    plt.close()
    print(f"✅ 2. Rapport métriques par classe sauvegardé: {os.path.join(save_dir, '02_metrics_by_class.png')}")

def plot_confusion_matrix(labels, preds, class_names, save_dir):
    """3. Matrice de confusion"""
    plt.figure(figsize=(10, 8))
    
    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Matrice de Confusion', pad=20, fontsize=16, fontweight='bold')
    plt.xlabel('Prédictions', labelpad=15, fontsize=12)
    plt.ylabel('Vraies étiquettes', labelpad=15, fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Ajouter les pourcentages
    # total = np.sum(cm)
    # for i in range(len(class_names)):
    #     for j in range(len(class_names)):
    #         percentage = cm[i, j] / total * 100
    #         plt.text(j + 0.5, i + 0.7, f'{percentage:.1f}%', 
    #                 ha='center', va='center', fontsize=8, color='red')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '03_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 3. Matrice de confusion sauvegardée: {os.path.join(save_dir, '03_confusion_matrix.png')}")

def plot_metrics_comparison(labels, preds, class_names, save_dir):
    """4. Comparaison des métriques par classe"""
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    df_report = pd.DataFrame(report).transpose().drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    
    precision_scores = [df_report.loc[cls, 'precision'] for cls in class_names]
    recall_scores = [df_report.loc[cls, 'recall'] for cls in class_names]
    f1_scores = [df_report.loc[cls, 'f1-score'] for cls in class_names]
    
    plt.figure(figsize=(12, 8))
    
    # Créer un DataFrame pour la comparaison
    metrics_df = pd.DataFrame({
        'Precision': precision_scores,
        'Recall': recall_scores,
        'F1-Score': f1_scores
    }, index=class_names)
    
    # Plot avec des barres groupées
    ax = metrics_df.plot(kind='bar', width=0.8, figsize=(12, 8))
    plt.title('Comparaison des Métriques par Classe', pad=20, fontsize=16, fontweight='bold')
    plt.xlabel('Classes', labelpad=15, fontsize=12)
    plt.ylabel('Score', labelpad=15, fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.1)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Ajouter les valeurs sur les barres
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '04_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 4. Comparaison des métriques par classe sauvegardée: {os.path.join(save_dir, '04_metrics_comparison.png')}")

def main(args):
    # Configuration
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # 1. Chargement du modèle
        print("Chargement du modèle...")
        model = load_model(args.model_path, config, device)
        
        # 2. Chargement des données
        print("Chargement des données de test...")
        _, test_transform = get_transforms(mean=config['data']['mean'], std=config['data']['std'])
        (_, _), (_, _), (test_images, test_labels) = create_balanced_splits(config['data']['data_dir'])
        
        if not test_images:
            raise ValueError(f"Aucune image de test trouvée dans {config['data']['data_dir']}")
        
        test_dataset = ArchitectureDataset(test_images, test_labels, test_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=config['data']['num_workers']
        )
        
        # 3. Noms de classes
        class_names = [
            'AmericanFoursquare',
            'Art',
            'Byzantine',
            'Gothic',
            'International'
        ]
        
        # 4. Évaluation
        print("Évaluation en cours...")
        labels, preds, probs = evaluate_model(model, test_loader, device, class_names)
        
        # 5. Génération des visualisations
        print("\nGénération des visualisations...")
        
        # 1. Plot d'entraînement
        if args.history_path and os.path.exists(args.history_path):
            plot_training_history(args.history_path, args.output_dir)
        else:
            print("⚠️ Fichier d'historique non trouvé, skip du plot d'entraînement")
        
        # 2. Rapport métriques par classe
        plot_metrics_by_class(labels, preds, class_names, args.output_dir)
        
        # 3. Matrice de confusion
        plot_confusion_matrix(labels, preds, class_names, args.output_dir)
        
        # 4. Comparaison des métriques par classe
        plot_metrics_comparison(labels, preds, class_names, args.output_dir)
        
        # 6. Affichage console des résultats
        print("\n" + "="*60)
        print("RÉSULTATS D'ÉVALUATION".center(60))
        print("="*60)
        print("\nClassification Report:")
        print(classification_report(labels, preds, target_names=class_names))
        
        print("\nMétriques Globales:")
        print(f"- Accuracy: {accuracy_score(labels, preds):.4f}")
        print(f"- Precision (moyenne): {precision_score(labels, preds, average='macro'):.4f}")
        print(f"- Recall (moyenne): {recall_score(labels, preds, average='macro'):.4f}")
        print(f"- F1-score (moyenne): {f1_score(labels, preds, average='macro'):.4f}")
        
        print(f"\n✅ Évaluation terminée. Toutes les visualisations sont sauvegardées dans: {args.output_dir}")
        print("\nFichiers générés:")
        print("  1. 01_training_history.png - Plot d'entraînement")
        print("  2. 02_metrics_by_class.png - Rapport métriques par classe")
        print("  3. 03_confusion_matrix.png - Matrice de confusion")
        print("  4. 04_metrics_comparison.png - Comparaison des métriques")
    
    except Exception as e:
        print(f"\n❌ Erreur: {str(e)}")
        sys.exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extraction de l\'évaluation du modèle de classification architecturale')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Chemin vers le modèle pré-entraîné')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Fichier de configuration (défaut: config.yaml)')
    parser.add_argument('--history_path', type=str, default=None,
                       help='Chemin vers l\'historique d\'entraînement (optionnel)')
    parser.add_argument('--output_dir', type=str, default='evaluation_extraction',
                       help='Dossier de sortie (défaut: evaluation_extraction)')
    
    args = parser.parse_args()
    main(args) 