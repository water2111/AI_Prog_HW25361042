import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim

class DemandNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def run_prediction(df):
    demand = df.groupby(['PULocationID', 'pickup_hour', 'pickup_weekday']).size().reset_index(name='demand')
    loc_counts = df['PULocationID'].value_counts()
    valid_locs = loc_counts[loc_counts > 100].index
    demand = demand[demand['PULocationID'].isin(valid_locs)]
    demand['is_weekend'] = demand['pickup_weekday'].isin([5,6]).astype(int)
    demand['is_peak'] = demand['pickup_hour'].isin([7,8,9,16,17,18,19]).astype(int)
    demand['loc_code'] = demand['PULocationID'].astype('category').cat.codes
    features = demand[['pickup_hour', 'pickup_weekday', 'is_weekend', 'is_peak', 'loc_code']]
    target = demand['demand']
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1,1)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_t = torch.tensor(y_test.values, dtype=torch.float32).view(-1,1)
    model = DemandNet(X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    train_losses, val_losses = [], []
    for epoch in range(50):
        model.train()
        perm = torch.randperm(X_train_t.size(0))
        for i in range(0, X_train_t.size(0), 256):
            idx = perm[i:i+256]
            optimizer.zero_grad()
            loss = criterion(model(X_train_t[idx]), y_train_t[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            tr_loss = criterion(model(X_train_t), y_train_t).item()
            val_loss = criterion(model(X_test_t), y_test_t).item()
        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        if (epoch+1)%10==0:
            print(f"Epoch {epoch+1}: Train Loss {tr_loss:.4f}, Val Loss {val_loss:.4f}")
    plt.plot(train_losses, label='Train'); plt.plot(val_losses, label='Val')
    plt.legend(); plt.title('Loss'); plt.savefig('outputs/nn_loss.png'); plt.close()
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).numpy().flatten()
    print(f"NN  MAE: {mean_absolute_error(y_test, y_pred):.2f}, RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    y_pred_rf = rf.predict(X_test_scaled)
    print(f"RF  MAE: {mean_absolute_error(y_test, y_pred_rf):.2f}, RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_rf)):.2f}")
    print("模型训练与对比完成。")
