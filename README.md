# Spacecraft Attitude Estimation — Multiplicative Extended Kalman Filter (MEKF)

A modular Python implementation of a **6-state Multiplicative Extended Kalman Filter (MEKF)** for 3D spacecraft attitude and gyroscope bias estimation, fusing high-rate **100 Hz gyroscope** measurements with low-rate **1 Hz Star Tracker** attitude updates.

## Key Features
* **Hamilton Quaternion Algebra (Scalar-First `[qw, qx, qy, qz]`):** Singularity-free attitude representation with closed-form $SO(3)$ exponential propagation and explicit double-cover handling.
* **Error-State MEKF Formulation:** Separates the 7-parameter nominal state ($\hat{q}, \hat{\mathbf{b}}$) from the 6-parameter tangent-space error state ($\delta\boldsymbol{\theta}, \delta\mathbf{b}$), avoiding covariance singularities.
* **Flight-Software Numerical Stability:** Discrete Farrenkopf process noise matrix $Q$ and **Joseph-form** covariance update ($P = (I - KH)P(I - KH)^T + KRK^T$) to preserve symmetry and positive definiteness.
* **Realistic 3D Slew Simulator:** Multi-axis sinusoidal slew maneuver with continuous-to-discrete Gyroscope Angular Random Walk (ARW), Rate Random Walk (RRW), and multiplicative Star Tracker noise.

## Project Architecture

```text
spacecraft-attitude-ekf/
├── src/
│   ├── utils.py        # Quaternion algebra, skew-symmetric matrix, Z-Y-X Euler conversion
│   ├── simulator.py    # 3D slew kinematics, Gyro (100 Hz) & Star Tracker (1 Hz) noise models
│   ├── ekf.py          # AttitudeMEKF class (predict, update, Joseph form)
│   └── main.py         # End-to-end 200 s pipeline, RMSE metrics, and diagnostic plots
├── results/            # Generated high-resolution diagnostic figures
├── requirements.txt
└── README.md
```

## Simulation & Filter Configuration
* **Duration:** 200 s ($\Delta t = 0.01\text{ s}$)
* **Gyroscope:** 100 Hz, ARW $\sigma_v = 10^{-4}\text{ rad/s}/\sqrt{\text{Hz}}$, RRW $\sigma_u = 10^{-5}\text{ rad/s}^2/\sqrt{\text{Hz}}$, initial true bias $[0.005, -0.003, 0.002]\text{ rad/s}$
* **Star Tracker:** 1 Hz, per-axis attitude noise $\sigma_{st} = 10^{-3}\text{ rad} \approx 0.057^\circ$
* **Initial Filter Error:** $[+5^\circ, -5^\circ, +5^\circ]$ attitude error, zero initial bias estimate ($\hat{\mathbf{b}}_0 = \mathbf{0}$)

## Steady-State Performance ($t \ge 50\text{ s}$)

| Metric | X-Axis | Y-Axis | Z-Axis | 3D Norm |
| :--- | :---: | :---: | :---: | :---: |
| **Attitude RMSE (deg)** | 0.0200 | 0.0232 | 0.0295 | **0.0425** |
| **Gyro Bias RMSE (rad/s)** | $2.85 \times 10^{-5}$ | $5.97 \times 10^{-5}$ | $6.82 \times 10^{-5}$ | **$9.50 \times 10^{-5}$** |

## Diagnostic Results

### 1. Ground Truth vs. MEKF Attitude (Z-Y-X Euler Angles)
![Attitude Euler Angles](results/attitude_euler.png)

### 2. 3-Axis Attitude Estimation Error & $\pm 3\sigma$ Covariance Bounds
![Attitude Error 3-Sigma](results/attitude_error_3sigma.png)

### 3. Gyroscope Bias Estimation Convergence
![Gyroscope Bias Estimation](results/gyro_bias_estimation.png)

## Quickstart

```bash
git clone https://github.com/artuminator/spacecraft-attitude-ekf.git
cd spacecraft-attitude-ekf
pip install -r requirements.txt
```

Run the full simulation and regenerate plots:
```bash
python src/main.py
```

Run module unit tests independently:
```bash
python src/utils.py
python src/simulator.py
python src/ekf.py
```