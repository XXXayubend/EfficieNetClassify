import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchsummary import summary

class OptimizedEfficientNetArch(nn.Module):
    def __init__(self, num_classes=5):
        super(OptimizedEfficientNetArch, self).__init__()
        # Charger le modèle pré-entraîné
        self.base_model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # Geler les couches basses
        for param in self.base_model.features[:5].parameters():
            param.requires_grad = False
            
        # Classifieur EXACTEMENT comme dans le checkpoint
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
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

    def forward(self, x):
        return self.base_model(x)

    def unfreeze_layers(self, current_epoch):
        """Dégel progressif plus intelligent"""
        if current_epoch >= 10:
            for name, param in self.backbone.named_parameters():
                if 'features.6' in name or 'features.7' in name:
                    param.requires_grad = True
        
        if current_epoch >= 10:
            for name, param in self.backbone.named_parameters():
                if 'features.4' in name or 'features.5' in name:
                    param.requires_grad = True
        
        if current_epoch >= 20:
            for name, param in self.backbone.named_parameters():
                if 'features.2' in name or 'features.3' in name:
                    param.requires_grad = True
    
    def print_model_summary(self, input_size=(3, 224, 224)):
        """Affiche un résumé détaillé du modèle"""
        device = next(self.parameters()).device
        print("\n" + "="*80)
        print(f"{'Model Summary':^80}")
        print("="*80)
        
        # Version avec torchsummary
        try:
            summary(self, input_size=input_size, device=device.type)
        except:
            print("Warning: torchsummary not available, showing simple summary instead")
            print(self)
        
        # Statistiques supplémentaires
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\nTotal params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print(f"Non-trainable params: {total_params - trainable_params:,}")
        print("="*80 + "\n")

if __name__ == '__main__':
    model = OptimizedEfficientNetArch(num_classes=5)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Model is on: {next(model.parameters()).device}")
    
    model.print_model_summary(input_size=(3, 224, 224))  