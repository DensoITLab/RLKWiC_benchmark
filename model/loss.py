import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # BCE loss without reduction
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Get probability using sigmoid
        probas = torch.sigmoid(logits)
        
        # Compute pt: probability of the true class
        pt = targets * probas + (1 - targets) * (1 - probas)
        
        # Focal term
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply alpha
        alpha_weight = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        loss = alpha_weight * focal_weight * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # 'none'
