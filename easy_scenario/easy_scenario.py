# ==============================================================================
# Cell 1: Library Installation and Hardware Configuration (Simple Scenario)
# ==============================================================================
import os
import torch

print("Installing PyTorch Geometric... Please wait.")
os.system("pip install -q torch-geometric")
print("Installation completed successfully!")

import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from matplotlib import animation
from IPython.display import HTML

# Defining a comprehensive function to seed randomness to ensure reproducibility
def seed_everything(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Hardware configuration to enforce deterministic gradient behavior on the GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Enabling deterministic behavior in PyTorch parallel algorithms
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# Seed Initialization
seed_everything(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Current Device: {device}")

# ==============================================================================
# Cell 2: Physical Robot Simulation under Simple and Regular Conditions (In-Distribution)
# ==============================================================================

def generate_easy_robot_data(timesteps=1500):
    # Ensuring consistency in the random selection of noise locations and faulty sensors across runs
    seed_everything(42)

    t = np.linspace(0, 60, timesteps)
    split_idx = int(0.8 * timesteps)

    # Completely identical and smooth motion equations for the entire duration (training and testing)
    theta_0 = 0.5 * np.sin(0.4 * t)
    theta_1 = 0.4 * np.cos(0.7 * t) + 0.2 * theta_0
    theta_2 = 0.3 * np.sin(1.1 * t) - 0.3 * theta_1
    theta_3 = 0.2 * np.cos(1.4 * t) + 0.4 * theta_2

    omega_0 = np.gradient(theta_0, t)
    omega_1 = np.gradient(theta_1, t)
    omega_2 = np.gradient(theta_2, t)
    omega_3 = np.gradient(theta_3, t)

    clean_data = np.zeros((timesteps, 4, 2))
    clean_data[:, 0, 0] = theta_0; clean_data[:, 0, 1] = omega_0
    clean_data[:, 1, 0] = theta_1; clean_data[:, 1, 1] = omega_1
    clean_data[:, 2, 0] = theta_2; clean_data[:, 2, 1] = omega_2
    clean_data[:, 3, 0] = theta_3; clean_data[:, 3, 1] = omega_3

    input_data = clean_data.copy()

    # Applying mild sensor failure (10% dropout and 10% light noise with a standard deviation of 0.3 radians)
    fault_indices = np.random.choice(timesteps, size=int(timesteps * 0.10), replace=False)
    input_data[fault_indices, 2, :] = 0.0

    noise_indices = np.random.choice(timesteps, size=int(timesteps * 0.10), replace=False)
    input_data[noise_indices, 2, :] += np.random.normal(0, 0.3, size=(len(noise_indices), 2)) 

    return input_data, clean_data, split_idx

input_dynamics, target_dynamics, split_index = generate_easy_robot_data()
print("Easy In-Distribution Dataset generated successfully.")

# ==============================================================================
# Cell 3: Converting data to graph format with sequential train-test split
# ==============================================================================

# Locking the seed before graph construction and allocating loader order to ensure completely identical batches
seed_everything(42)

edge_index = torch.tensor([
    [0, 1, 1, 2, 2, 3],
    [1, 0, 2, 1, 3, 2]
], dtype=torch.long)

def build_pyg_dataset(input_data, target_data, edge_index):
    dataset = []
    timesteps = input_data.shape[0]
    for t in range(timesteps - 1):
        x = torch.tensor(input_data[t], dtype=torch.float)
        y = torch.tensor(target_data[t+1, :, 0:1], dtype=torch.float)
        graph_data = Data(x=x, edge_index=edge_index, y=y)
        dataset.append(graph_data)
    return dataset

graph_dataset = build_pyg_dataset(input_dynamics, target_dynamics, edge_index)

train_dataset = graph_dataset[:split_index]
test_dataset = graph_dataset[split_index:]

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

print(f"Data Splits Created. Train={len(train_dataset)}, Test={len(test_dataset)}")

# ==============================================================================
# Cell 4: Defining the Architecture of 4 Competing Models
# ==============================================================================

# 1. Non-graph Model (Vanilla MLP)
class VanillaMLP(nn.Module):
    def __init__(self, num_nodes=4, in_features=2, out_features=1):
        super(VanillaMLP, self).__init__()
        self.fc1 = nn.Linear(num_nodes * in_features, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, num_nodes * out_features)
        self.num_nodes = num_nodes

    def forward(self, data):
        batch_size = data.num_graphs
        x = data.x.view(batch_size, self.num_nodes * 2)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        out = self.fc3(x)
        return out.view(-1, 1)

# 2. Basic Graph Model (Vanilla GCN)
class VanillaGCN(nn.Module):
    def __init__(self, in_features=2, hidden_dim=64, out_features=1):
        super(VanillaGCN, self).__init__()
        self.conv1 = GCNConv(in_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, out_features)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# 3. Graph Attention Model (Vanilla GAT)
class VanillaGAT(nn.Module):
    def __init__(self, in_features=2, hidden_dim=64, out_features=1):
        super(VanillaGAT, self).__init__()
        self.conv1 = GATConv(in_features, hidden_dim, heads=1)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=1)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, out_features)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# 4. Proposed PIFT-GNN Model
class PIFT_GNN(nn.Module):
    def __init__(self, in_features=2, hidden_dim=64, out_features=1):
        super(PIFT_GNN, self).__init__()
        self.conv1 = SAGEConv(in_features, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, out_features)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# ==============================================================================
# Cell 5: Defining Computational Functions for 5 Regression Metrics and Training with Full Plotting History
# ==============================================================================

joint_lower_limits = torch.tensor([-1.5, -1.0, -0.8, -0.5], device=device)
joint_upper_limits = torch.tensor([1.5, 1.0, 0.8, 0.5], device=device)

lower_limits_np = joint_lower_limits.cpu().numpy()
upper_limits_np = joint_upper_limits.cpu().numpy()

def physics_informed_loss(predictions, targets, num_graphs, lam=0.1):
    huber_loss = F.smooth_l1_loss(predictions, targets)

    lower_bounds = joint_lower_limits.repeat(num_graphs).unsqueeze(1)
    upper_bounds = joint_upper_limits.repeat(num_graphs).unsqueeze(1)

    violation_upper = torch.relu(predictions - upper_bounds)
    violation_lower = torch.relu(lower_bounds - predictions)
    physics_penalty = torch.mean(violation_upper**2 + violation_lower**2)

    return huber_loss, physics_penalty

def compute_regression_metrics(predictions, targets):
    mse = np.mean((targets - predictions) ** 2)
    mae = np.mean(np.abs(targets - predictions))
    rmse = np.sqrt(mse)

    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets, axis=0)) ** 2)
    r2 = 1.0 - (ss_res / (ss_tot + 1e-8))

    total_predictions = predictions.shape[0] * predictions.shape[1]
    violations = 0
    for j in range(4):
        viol_lower = predictions[:, j] < lower_limits_np[j]
        viol_upper = predictions[:, j] > upper_limits_np[j]
        violations += np.sum(viol_lower | viol_upper)

    safety_rate = (1.0 - (violations / total_predictions)) * 100.0

    return mse, mae, rmse, r2, safety_rate

def train_and_evaluate_model(model, is_pift=False, epochs=200):
    # Deterministically resetting the random state to ensure consistent batch shuffling in each training run
    seed_everything(42)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Dictionary for recording training and evaluation history
    history = {
        'epochs': [],
        'train_loss': [],
        'test_safety': [],
        'test_mse': [],
        'test_mae': [],
        'test_rmse': [],
        'test_r2': []
    }

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            predictions = model(batch)

            if is_pift:
                huber_loss, physics_penalty = physics_informed_loss(predictions, batch.y, batch.num_graphs, lam=0.8)
                loss = huber_loss + 0.8 * physics_penalty
            else:
                loss = F.mse_loss(predictions, batch.y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # Comprehensive evaluation at the end of each epoch to simultaneously extract smooth convergence curves
        model.eval()
        temp_preds = []
        temp_targets = []
        with torch.no_grad():
            for data in test_loader:
                data = data.to(device)
                pred = model(data)
                temp_preds.append(pred.cpu().numpy().flatten())
                temp_targets.append(data.y.cpu().numpy().flatten())
        temp_preds = np.array(temp_preds)
        temp_targets = np.array(temp_targets)
        mse_val, mae_val, rmse_val, r2_val, safety_val = compute_regression_metrics(temp_preds, temp_targets)

        # Storing values in the dictionary
        history['epochs'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['test_safety'].append(safety_val)
        history['test_mse'].append(mse_val)
        history['test_mae'].append(mae_val)
        history['test_rmse'].append(rmse_val)
        history['test_r2'].append(r2_val)

        # Printing numerical progress to the console every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model_name = "PIFT-GNN" if is_pift else model.__class__.__name__
            print(f"[{model_name}] Epoch {epoch+1:03d}/{epochs:03d} | Train Loss: {avg_train_loss:.6f} | Test Safety: {safety_val:.2f}% | Test MSE: {mse_val:.5f}")

    # Extracting final test predictions
    model.eval()
    all_joint_predictions = []
    all_joint_targets = []

    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            pred = model(data)
            all_joint_predictions.append(pred.cpu().numpy().flatten())
            all_joint_targets.append(data.y.cpu().numpy().flatten())

    all_joint_predictions = np.array(all_joint_predictions)
    all_joint_targets = np.array(all_joint_targets)

    metrics = compute_regression_metrics(all_joint_predictions, all_joint_targets)

    return all_joint_predictions, metrics, history

# ==============================================================================
# Cell 6: Running simultaneous training and presenting the 5-parameter benchmark under easy conditions
# ==============================================================================
epochs_to_train = 200

print("Training Model 1/4: Vanilla MLP (Easy Scenario)...")
seed_everything(42) # Ensuring completely identical initial weights in each iteration
mlp_model = VanillaMLP()
mlp_preds, mlp_metrics, mlp_hist = train_and_evaluate_model(mlp_model, is_pift=False, epochs=epochs_to_train)

print("\nTraining Model 2/4: Vanilla GCN (Easy Scenario)...")
seed_everything(42)
gcn_model = VanillaGCN()
gcn_preds, gcn_metrics, gcn_hist = train_and_evaluate_model(gcn_model, is_pift=False, epochs=epochs_to_train)

print("\nTraining Model 3/4: Vanilla GAT (Easy Scenario)...")
seed_everything(42)
gat_model = VanillaGAT()
gat_preds, gat_metrics, gat_hist = train_and_evaluate_model(gat_model, is_pift=False, epochs=epochs_to_train)

print("\nTraining Model 4/4: Proposed PIFT-GNN (Easy Scenario)...")
seed_everything(42)
pift_model = PIFT_GNN()
pift_preds, pift_metrics, pift_hist = train_and_evaluate_model(pift_model, is_pift=True, epochs=epochs_to_train)

# Printing a highly stable and reproducible evaluation table
print("\n" + "="*95)
print("              ROBUST ROBOTIC BENCHMARK ON EASY IN-DISTRIBUTION CONDITIONS             ")
print("="*95)
print(f"{'Model Name / Evaluation Metric':<35} | {'MSE ⬇️':<10} | {'MAE (Rad) ⬇️':<12} | {'RMSE ⬇️':<10} | {'R² Score ⬆️':<10} | {'Safety Rate ⬆️':<12}")
print("-"*95)
print(f"{'Model 1 (Non-Graph Baseline: MLP)':<35} | {mlp_metrics[0]:.5f}  | {mlp_metrics[1]:.5f}      | {mlp_metrics[2]:.5f}  | {mlp_metrics[3]:.4f}   | {mlp_metrics[4]:.2f}%")
print(f"{'Model 2 (Standard Graph: GCN)':<35} | {gcn_metrics[0]:.5f}  | {gcn_metrics[1]:.5f}      | {gcn_metrics[2]:.5f}  | {gcn_metrics[3]:.4f}   | {gcn_metrics[4]:.2f}%")
print(f"{'Model 3 (Attention Graph: GAT)':<35} | {gat_metrics[0]:.5f}  | {gat_metrics[1]:.5f}      | {gat_metrics[2]:.5f}  | {gat_metrics[3]:.4f}   | {gat_metrics[4]:.2f}%")
print(f"{'Model 4 (Proposed: PIFT-GNN)':<35} | {pift_metrics[0]:.5f}  | {pift_metrics[1]:.5f}      | {pift_metrics[2]:.5f}  | {pift_metrics[3]:.4f}   | {pift_metrics[4]:.2f}%")
print("="*95)
# ==============================================================================
# Plotting a comprehensive 2x3 subplot grid (6 plots) for publication in a scientific paper (easy scenario)
# ==============================================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# List of models, colors, and styles for plotting
models_data = [
    ('Vanilla MLP', mlp_hist, 'orange', '-'),
    ('Vanilla GCN', gcn_hist, 'blue', '-'),
    ('Vanilla GAT', gat_hist, 'purple', '-'),
    ('Proposed PIFT-GNN', pift_hist, 'crimson', '--')
]

# Defining the specifications for each of the 6 subplots (title, labels, and dictionary fields)
subplots_config = [
    (0, 0, 'train_loss', 'Training Loss', 'Loss Value', 'Training Loss Convergence'),
    (0, 1, 'test_safety', 'Test Safety Rate (%)', 'Percentage (%)', 'Test Safety Rate Progression'),
    (0, 2, 'test_r2', 'Test $R^2$ Score', 'R² Value', 'Test $R^2$ Score Progression'),
    (1, 0, 'test_mse', 'Test MSE ⬇️', 'Error Value', 'Test MSE Convergence'),
    (1, 1, 'test_mae', 'Test MAE (Rad) ⬇️', 'Error (Rad)', 'Test MAE Convergence'),
    (1, 2, 'test_rmse', 'Test RMSE ⬇️', 'Error Value', 'Test RMSE Convergence')
]

# Plotting data on each individual plot
for row, col, key, y_label, units, title in subplots_config:
    ax = axes[row, col]
    for label, hist, color, style in models_data:
        # Increasing line width for the proposed model
        lw = 3 if 'Proposed' in label else 2
        ax.plot(hist['epochs'], hist[key], label=label, color=color, linestyle=style, linewidth=lw)

    ax.set_xlabel('Epochs', fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=9, loc='best')

plt.tight_layout()
plt.show()

# ==============================================================================
# Cell 7: Calculating forward kinematics and rendering simultaneous dual animations in the simple scenario
# ==============================================================================

# 1. Extracting actual joint angles
true_angles = []
for data in test_loader:
    true_angles.append(data.y.cpu().numpy().flatten())
true_angles = np.array(true_angles)

# 2. Physical forward kinematics function
def forward_kinematics(joint_angles, link_lengths=[1.0, 0.8, 0.6, 0.4]):
    x_coords = [0.0]
    y_coords = [0.0]
    phi = 0.0
    for i in range(len(link_lengths)):
        phi += joint_angles[i]
        x_next = x_coords[-1] + link_lengths[i] * np.cos(phi)
        y_next = y_coords[-1] + link_lengths[i] * np.sin(phi)
        x_coords.append(x_next)
        y_coords.append(y_next)
    return np.array(x_coords), np.array(y_coords)
# 3. Preparing the dual animation rendering environment
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# First subplot (GNN vs. MLP)
ax1.set_xlim(-3.0, 3.0)
ax1.set_ylim(-3.0, 3.0)
ax1.set_aspect('equal')
ax1.grid(True, linestyle=':')
ax1.set_title("Proposed GNN vs. Non-Graph MLP Baseline (Easy)", fontsize=12)

# Second subplot (GNN vs. GCN & GAT)
ax2.set_xlim(-3.0, 3.0)
ax2.set_ylim(-3.0, 3.0)
ax2.set_aspect('equal')
ax2.grid(True, linestyle=':')
ax2.set_title("Proposed GNN vs. Classical GNNs (GCN & GAT) (Easy)", fontsize=12)

# Lines for the first plot
line_true1, = ax1.plot([], [], color='black', linewidth=4, label='Ground Truth')
line_mlp, = ax1.plot([], [], color='orange', linestyle=':', linewidth=2, label='Vanilla MLP (Optimal)')
line_pift1, = ax1.plot([], [], color='crimson', linestyle='--', linewidth=3, label='Proposed PIFT-GNN')
points_true1 = ax1.scatter([], [], color='black', s=50, zorder=5)
points_pift1 = ax1.scatter([], [], color='crimson', s=40, zorder=6)
ax1.legend(loc='upper right', fontsize=9)

# Lines for the second plot
line_true2, = ax2.plot([], [], color='black', linewidth=4, label='Ground Truth')
line_gcn, = ax2.plot([], [], color='blue', linestyle=':', linewidth=2, label='Vanilla GCN')
line_gat, = ax2.plot([], [], color='purple', linestyle='-.', linewidth=2, label='Vanilla GAT')
line_pift2, = ax2.plot([], [], color='crimson', linestyle='--', linewidth=3, label='Proposed PIFT-GNN')
points_true2 = ax2.scatter([], [], color='black', s=50, zorder=5)
points_pift2 = ax2.scatter([], [], color='crimson', s=40, zorder=6)
ax2.legend(loc='upper right', fontsize=9)

num_frames = 100

def init():
    line_true1.set_data([], [])
    line_mlp.set_data([], [])
    line_pift1.set_data([], [])

    line_true2.set_data([], [])
    line_gcn.set_data([], [])
    line_gat.set_data([], [])
    line_pift2.set_data([], [])
    return line_true1, line_mlp, line_pift1, line_true2, line_gcn, line_gat, line_pift2

def animate(frame_idx):
    x_t, y_t = forward_kinematics(true_angles[frame_idx])
    x_m, y_m = forward_kinematics(mlp_preds[frame_idx])
    x_g, y_g = forward_kinematics(gcn_preds[frame_idx])
    x_a, y_a = forward_kinematics(gat_preds[frame_idx])
    x_p, y_p = forward_kinematics(pift_preds[frame_idx])

    # Updating the left side
    line_true1.set_data(x_t, y_t)
    points_true1.set_offsets(np.column_stack((x_t, y_t)))
    line_mlp.set_data(x_m, y_m)
    line_pift1.set_data(x_p, y_p)
    points_pift1.set_offsets(np.column_stack((x_p, y_p)))

    # Updating the right side
    line_true2.set_data(x_t, y_t)
    points_true2.set_offsets(np.column_stack((x_t, y_t)))
    line_gcn.set_data(x_g, y_g)
    line_gat.set_data(x_a, y_a)
    line_pift2.set_data(x_p, y_p)
    points_pift2.set_offsets(np.column_stack((x_p, y_p)))

    return line_true1, line_mlp, line_pift1, line_true2, line_gcn, line_gat, line_pift2

anim = animation.FuncAnimation(fig, animate, init_func=init, frames=num_frames, interval=40, blit=True)
plt.close()

HTML(anim.to_html5_video())