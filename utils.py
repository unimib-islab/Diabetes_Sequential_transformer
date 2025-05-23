
import torch
import torch.nn as nn
import numpy as np

class Weighted_mse_loss(nn.Module):

    def __init__(self, bin_weights, device, scaler):
        super().__init__()

        self.weights = bin_weights.to(device)
        # 70 and 250 are normalized
        self.hypo_threshold = scaler.transform(np.expand_dims(np.array([70]), axis=0))[0,0]
        self.hyper_threshold = scaler.transform(np.expand_dims(np.array([250]), axis=0))[0,0]
        
    def forward(self, pred, target):

        current_weigths = torch.zeros_like(target)
        current_weigths[:,:] = self.weights[1] # normal_events
        current_weigths[target < self.hypo_threshold] = self.weights[0]
        current_weigths[target > self.hyper_threshold] = self.weights[2]

        return torch.sum(current_weigths * (pred - target) ** 2)