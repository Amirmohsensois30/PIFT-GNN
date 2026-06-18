
# Physics-Informed Fault-Tolerant Graph Neural Networks (PIFT-GNN)

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0-ee4c2c.svg)](https://pytorch.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-%3E%3D2.3-34a853.svg)](https://pyg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official implementation, comparative baselines, and comprehensive experimental suites for **PIFT-GNN (Physics-Informed Fault-Tolerant Graph Neural Network)**. The framework is designed for robust joint state estimation in a 4-Degree-of-Freedom (4-DOF) robotic manipulator operating under severe joint sensor anomalies, noise, and out-of-distribution (OOD) trajectory perturbations.

---

##  Research Overview & Architectural Intuition

Purely data-driven architectures often fail when deployed on real-world robotic systems undergoing hardware anomalies. A single joint sensor dropout can lead standard Multi-Layer Perceptrons (MLPs) or isotropic Graph Neural Networks (like GCNs) to yield physically impossible state estimations, potentially causing joint saturation, mechanical wear, or unsafe trajectories.

**PIFT-GNN** addresses these challenges through two core paradigms:
1. **Spatio-Temporal Feature Isolation via SAGEConv:** By leveraging `SAGEConv` layers, the model separates a node’s local representations from aggregated neighbor features. When a sensor at Node $v$ drops out (reads $0.0$), PIFT-GNN isolates this local failure and reconstructs the true joint state by propagating spatial features from non-failed adjacent joints (e.g., Node $v-1$ and Node $v+1$).
2. **Hybrid Physics-Informed Optimization Loss:** We incorporate kinematic constraints directly into the loss function via a quadratic boundary penalty. This restricts predictions within physical joint limits without limiting training dynamics within safe operational zones.

---

##  Mathematical Formulation

### 1. Graph Representation of the Kinematic Chain
The 4-DOF manipulator is represented as an undirected graph $G = (V, E)$, where:
*   $V = \{0, 1, 2, 3\}$ corresponds to the four rotary joints.
*   The bidirectional connectivity matrix $E$ defines adjacent mechanical linkages:
    $$E = \{(0,1), (1,0), (1,2), (2,1), (2,3), (3,2)\}$$
*   The node feature vector $x_i \in \mathbb{R}^2$ at time $t$ encapsulates the measured joint state:
    $$x_i^{(t)} = [\theta_i^{(t)}, \omega_i^{(t)}]^T$$
    where $\theta_i$ is the joint angle and $\omega_i$ is the joint angular velocity.

### 2. Physics-Informed Boundary Loss
To prevent the model from outputting out-of-boundary kinematics, we optimize a multi-objective loss function:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Huber}} + \lambda \mathcal{L}_{\text{physics}}$$

where $\lambda$ scales the physical regularization penalty. The boundary violation term $\mathcal{L}_{\text{physics}}$ penalizes deviations outside the lower ($\theta_{\text{min}}$) and upper ($\theta_{\text{max}}$) physical joint boundaries using a Rectified Linear Unit (ReLU) formulation:

$$\mathcal{L}_{\text{physics}} = \frac{1}{N} \sum_{i=1}^{N} \left( \text{ReLU}(\hat{y}_i - \theta_{\text{max}})^2 + \text{ReLU}(\theta_{\text{min}} - \hat{y}_i)^2 \right)$$

---
## Repository Directory Tree

To maintain reproducibility and academic clarity, the codebase is organized as follows:

```text
PIFT-GNN/
├── README.md
├── requirements.txt
│
├── easy_scenario/
│   ├── easy_scenario.py
│   └── easy_scenario.ipynb
│
└── hard_scenario/
    ├── hard_scenario.py
    └── hard_scenario.ipynb
```

### Directory Description

| Directory / File | Description |
|------------------|-------------|
| `README.md` | Project documentation and theoretical overview |
| `requirements.txt` | Python package dependencies |
| `easy_scenario/` | In-distribution evaluation experiments |
| `hard_scenario/` | Out-of-distribution (OOD) evaluation experiments |

---

## Benchmarked Scenarios

We rigorously evaluate PIFT-GNN against three widely used baseline architectures:

- Vanilla MLP
- Vanilla GCN
- Vanilla GAT

The evaluation is conducted under two robotic simulation settings consisting of 1,500 timesteps, using an 80% training split and a 20% testing split.

| Parameter / Feature | Easy Scenario (In-Distribution) | Hard Scenario (Out-of-Distribution - OOD) |
|---------------------|---------------------------------|-------------------------------------------|
| **Trajectory Type** | Smooth low-frequency sinusoidal motion | Smooth training phase → chaotic high-frequency testing phase |
| **Sensor Failure Rate** | 10% random joint sensor dropouts | 10% dropouts during training → 25% dropout on Joint 2 during testing |
| **Additive Noise** | Mild Gaussian noise (σ = 0.3 rad) | Severe Gaussian noise (σ = 1.2 rad) on Joint 2 during testing |
| **Boundary Strictness** | Standard joint limits | Tightened limits on Joint 3 (±0.3 rad) to trigger physics penalties |
| **Physics Regularization Weight** | λ = 0.8 | λ = 2.0 |

---

## Installation and Environment Setup

We recommend creating a dedicated virtual environment to ensure package isolation and reproducibility.

### Standard Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/PIFT-GNN.git

# Enter project directory
cd PIFT-GNN

# Create a virtual environment
python -m venv venv

# Activate environment (Linux / macOS)
source venv/bin/activate

# Activate environment (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Execution and Usage

Both scenarios can be executed either from the command line or through Jupyter Notebook.

### Running from the Command Line

The scripts automatically:

- Train all competing models
- Evaluate benchmark metrics
- Generate convergence plots
- Produce comparative performance results

#### Easy Scenario (In-Distribution)

```bash
python easy_scenario/easy_scenario.py
```

#### Hard Scenario (Out-of-Distribution)

```bash
python hard_scenario/hard_scenario.py
```

---

### Running with Jupyter Notebook

For interactive experimentation and visualization:

```bash
jupyter lab
```

Open the desired notebook inside:

- `easy_scenario/`
- `hard_scenario/`

and execute all cells.

The notebooks additionally provide dynamic robotic arm visualizations generated through Matplotlib animation utilities.

---

## Example Benchmark Output

After execution, the framework prints training logs and a comparative evaluation table similar to the following:

| Model | MSE ↓ | MAE (rad) ↓ | RMSE ↓ | R² Score ↑ | Safety Rate ↑ |
|---------|---------|---------|---------|---------|---------|
| MLP Baseline | 0.13126 | 0.23776 | 0.36230 | -0.7709 | 90.97% |
| GCN Baseline | 2.29420 | 0.86402 | 1.51466 | -29.9521 | 69.31% |
| GAT Baseline | 0.06519 | 0.19399 | 0.25532 | 0.1205 | 96.82% |
| PIFT-GNN | 0.10620 | 0.11291 | 0.32588 | -0.4328 | 92.22% |

*Values shown above are representative examples and may vary depending on the experimental configuration.*

---

## Determinism and Scientific Reproducibility

To ensure reproducible experimental results, both scenarios utilize a dedicated `seed_everything()` routine that synchronizes randomness across all major computational libraries.

The reproducibility pipeline controls:

- Python random state
- NumPy random state
- PyTorch CPU operations
- PyTorch GPU operations
- Deterministic algorithm selection
- CUDA backend behavior
- CUDNN deterministic settings

This design minimizes stochastic variation between runs and promotes reliable scientific evaluation across different hardware and software environments.

---

## Notes

- All experiments are implemented using PyTorch and PyTorch Geometric.
- The framework is designed for fault-tolerant robotic state estimation.
- The hard scenario evaluates robustness under severe sensor degradation and out-of-distribution conditions.
- Physics-informed regularization improves safety and physical consistency of predictions.

---




