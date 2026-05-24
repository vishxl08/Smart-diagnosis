import torch
import torch.nn as nn
import itertools
import numpy as np
from .membership import GaussianMembership

class ANFIS(nn.Module):
    def __init__(self, num_features, num_mfs=3):
        super(ANFIS, self).__init__()
        self.num_features = num_features
        self.num_mfs = num_mfs
        
        # Layer 1: Fuzzification
        self.fuzzify = GaussianMembership(num_features, num_mfs)
        
        # Layer 2 & 3: Rules and Normalization
        # Generate all possible rule combinations
        self.rules = list(itertools.product(range(num_mfs), repeat=num_features))
        self.num_rules = len(self.rules)
        print(f"ANFIS initialized with {self.num_rules} rules.")
        
        # Layer 4: Consequents
        # For simplicity in binary classification, it is a Zero-order Sugeno model
        self.consequents = nn.Parameter(torch.randn(self.num_rules, 1))

    def forward(self, x):
        batch_size = x.shape[0]
        
        # Fuzzification
        # mfs shape: (batch_size, num_features, num_mfs)
        mfs = self.fuzzify(x)
        
        # Rule Firing Strengths (T-Norm: Product)
        # Pre-allocate firing strengths matrix
        firing_strengths = torch.empty((batch_size, self.num_rules), device=x.device)
        
        for rule_idx, rule in enumerate(self.rules):
            # To avoid vanishing products, we can also use torch.min (fuzzy AND), 
            # but product is differentiable and standard for ANFIS.
            rule_eval = mfs[:, 0, rule[0]]
            for feat_idx in range(1, self.num_features):
                rule_eval = rule_eval * mfs[:, feat_idx, rule[feat_idx]]
            firing_strengths[:, rule_idx] = rule_eval
            
        # Normalization
        sum_firing = torch.sum(firing_strengths, dim=1, keepdim=True)
        normalized_firing = firing_strengths / torch.clamp(sum_firing, min=1e-8)
        
        # Defuzzification
        output = torch.matmul(normalized_firing, self.consequents)
        
        # Classification limit to [0, 1] probability
        return torch.sigmoid(output)

def train_anfis(model, X_train, y_train, epochs=100, lr=0.01):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    X_tensor = torch.FloatTensor(X_train)
    y_tensor = torch.FloatTensor(y_train).view(-1, 1)
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
            
    return model
