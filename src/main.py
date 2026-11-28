import os
import numpy as np
import matplotlib.pyplot as plt

from simulator import run_simulation
from ekf import AttitudeMEKF
from utils import quat_multiply, quat_conjugate, quat_normalize, quat_to_euler


def compute_attitude_error_deg(q_true, q_est):
    """Compute the 3-axis multiplicative attitude error in degrees.

    Parameters
    ----------
    q_true : array_like, shape (4,)
        True attitude quaternion [qw, qx, qy, qz].
    q_est : array_like, shape (4,)
        Estimated attitude quaternion [qw, qx, qy, qz].

    Returns
    -------
    np.ndarray, shape (3,)
        3-axis small-angle attitude error [ex, ey, ez] in degrees.
    """
    dq = quat_multiply(quat_conjugate(q_true), q_est)
    if dq[0] < 0.0:
        dq = -dq
    return np.rad2deg(2.0 * dq[1:4])


def main():
    """Run the full 200 s attitude estimation pipeline and generate diagnostic plots."""
    # Simulation & filter parameters
    duration = 200.0
    dt = 0.01
    sigma_v = 1e-4
    sigma_u = 1e-5
    sigma_st = 1e-3

    # 1. Run simulation
    data = run_simulation(
        duration=duration,
        dt=dt,
        sigma_v=sigma_v,
        sigma_u=sigma_u,
        sigma_st=sigma_st,
        seed=42,
        save_path="data/sim_data.csv",
    )

    t = data["t"]
    q_true = data["q_true"]
    b_true = data["b_true"]
    omega_meas = data["omega_meas"]
    q_st = data["q_st"]
    st_valid = data["st_valid"]
    N = len(t)

    # 2. Initialize AttitudeMEKF with 5 deg per-axis initial error and zero bias
    init_err_rad = np.deg2rad([5.0, -5.0, 5.0])
    dq_init = quat_normalize(np.array([1.0, *(0.5 * init_err_rad)], dtype=float))
    q0 = quat_normalize(quat_multiply(q_true[0], dq_init))
    b0 = np.zeros(3, dtype=float)
    P0 = np.diag([0.1**2, 0.1**2, 0.1**2, 0.01**2, 0.01**2, 0.01**2])

    ekf = AttitudeMEKF(q0, b0, P0, sigma_v, sigma_u, sigma_st)

    # 3. Pre-allocate history arrays
    q_est = np.zeros((N, 4), dtype=float)
    b_est = np.zeros((N, 3), dtype=float)
    euler_true = np.zeros((N, 3), dtype=float)
    euler_est = np.zeros((N, 3), dtype=float)
    att_err_deg = np.zeros((N, 3), dtype=float)
    sigma_att_deg = np.zeros((N, 3), dtype=float)

    # 4. Run MEKF loop (100 Hz predict, 1 Hz Star Tracker update)
    for k in range(N):
        if k > 0:
            ekf.predict(omega_meas[k - 1], dt)
        if st_valid[k] == 1:
            ekf.update(q_st[k])

        q_est[k] = ekf.q
        b_est[k] = ekf.b
        euler_true[k] = np.rad2deg(quat_to_euler(q_true[k]))
        euler_est[k] = np.rad2deg(quat_to_euler(ekf.q))
        att_err_deg[k] = compute_attitude_error_deg(q_true[k], ekf.q)
        sigma_att_deg[k] = np.rad2deg(np.sqrt(np.diag(ekf.P)[0:3]))

    # 5. Compute steady-state performance metrics (t >= 50 s)
    ss_mask = t >= 50.0
    att_rmse_deg = np.sqrt(np.mean(att_err_deg[ss_mask] ** 2, axis=0))
    bias_rmse = np.sqrt(np.mean((b_est[ss_mask] - b_true[ss_mask]) ** 2, axis=0))

    print("=== Steady-State MEKF Performance (t >= 50 s) ===")
    print(f"Attitude RMSE [X, Y, Z] (deg):   {att_rmse_deg.round(4)}")
    print(f"Total 3D Attitude RMSE (deg):    {np.linalg.norm(att_rmse_deg):.4f}")
    print(f"Gyro Bias RMSE [X, Y, Z] (rad/s): {np.array2string(bias_rmse, precision=6)}")

    # 6. Generate and save diagnostic plots
    os.makedirs("results", exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.35})

    # --- Plot 1: True vs Estimated Euler Angles ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    labels = ["Roll (deg)", "Pitch (deg)", "Yaw (deg)"]
    for i in range(3):
        axes[i].plot(t, euler_true[:, i], label="True", color="black", linewidth=1.6)
        axes[i].plot(t, euler_est[:, i], label="MEKF Estimate", color="#1f77b4", linestyle="--", linewidth=1.4)
        axes[i].set_ylabel(labels[i])
        axes[i].legend(loc="upper right")
    axes[0].set_title("Spacecraft Attitude: Ground Truth vs MEKF Estimate (Z-Y-X Euler)")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig("results/attitude_euler.png", dpi=300)
    plt.close(fig)

    # --- Plot 2: 3-Axis Attitude Error & ±3-Sigma Bounds ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    err_labels = [r"$\delta\theta_x$ (deg)", r"$\delta\theta_y$ (deg)", r"$\delta\theta_z$ (deg)"]
    for i in range(3):
        axes[i].plot(t, att_err_deg[:, i], label="Attitude Error", color="#1f77b4", linewidth=1.0)
        axes[i].plot(t, 3.0 * sigma_att_deg[:, i], label=r"$\pm 3\sigma$ Bound", color="#d62728", linestyle="--", linewidth=1.2)
        axes[i].plot(t, -3.0 * sigma_att_deg[:, i], color="#d62728", linestyle="--", linewidth=1.2)
        axes[i].set_ylabel(err_labels[i])
        axes[i].set_ylim(-0.25, 0.25)
        axes[i].legend(loc="upper right")
    axes[0].set_title(r"MEKF Attitude Estimation Error and $\pm 3\sigma$ Covariance Bounds")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig("results/attitude_error_3sigma.png", dpi=300)
    plt.close(fig)

    # --- Plot 3: True vs Estimated Gyroscope Bias ---
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    bias_labels = [r"$b_x$ (rad/s)", r"$b_y$ (rad/s)", r"$b_z$ (rad/s)"]
    for i in range(3):
        axes[i].plot(t, b_true[:, i], label="True Bias", color="black", linewidth=1.6)
        axes[i].plot(t, b_est[:, i], label="Estimated Bias", color="#2ca02c", linewidth=1.4)
        axes[i].set_ylabel(bias_labels[i])
        axes[i].legend(loc="right")
    axes[0].set_title("Gyroscope Bias Estimation Convergence")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig("results/gyro_bias_estimation.png", dpi=300)
    plt.close(fig)

    print("Saved plots to results/: attitude_euler.png, attitude_error_3sigma.png, gyro_bias_estimation.png")


if __name__ == "__main__":
    main()