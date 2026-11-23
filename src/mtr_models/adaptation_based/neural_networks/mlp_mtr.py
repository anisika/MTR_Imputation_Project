import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, RegressorMixin

class MLPMTRNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dims, num_targets):
        super(MLPMTRNetwork, self).__init__()
        
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = h_dim
            
        self.shared_net = nn.Sequential(*layers)
        
        self.output_layer = nn.Linear(prev_dim, num_targets)

    def forward(self, x):
        shared_representation = self.shared_net(x)
        return self.output_layer(shared_representation)

class MLPMTRRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, hidden_dims=(128, 64), epochs=100, lr=0.001, batch_size=32, random_state=42):
        self.hidden_dims = hidden_dims
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.random_state = random_state
        self.model_ = None
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, X, Y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        
        n_samples, input_dim = X.shape
        n_targets = Y.shape[1]
        
        self.model_ = MLPMTRNetwork(input_dim, self.hidden_dims, n_targets).to(self.device_)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        
        # استفاده از torch.tensor ایمن‌تر از FloatTensor است
        X_tensor = torch.tensor(X, dtype=torch.float32)
        Y_tensor = torch.tensor(Y, dtype=torch.float32)
        
        dataset = TensorDataset(X_tensor, Y_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        self.model_.train()
        for epoch in range(self.epochs):
            for batch_X, batch_Y in dataloader:
                batch_X, batch_Y = batch_X.to(self.device_), batch_Y.to(self.device_)
                
                optimizer.zero_grad()
                predictions = self.model_(batch_X)
                
                loss = criterion(predictions, batch_Y)
                loss.backward()
                optimizer.step()
                
        return self

    def predict(self, X):
        self.model_.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device_)
        
        with torch.no_grad():
            predictions = self.model_(X_tensor)
            
        return predictions.cpu().numpy()