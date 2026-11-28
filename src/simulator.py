import numpy as np
import os
from utils import quat_multiply, quat_normalize

def generate_true_omega(t) :

    """Generate the true 3D angular velocity profile for a multi-axis slew maneuver.

    Parameters
    t : float
        Current simulation time in seconds.

    Returns
    np.ndarray, shape (3,)
        True body angular velocity [wx, wy, wz] in rad/s.
    """

    # Multi-axial Slew maneuver
    wx = 0.05 * np.sin(0.05*t)
    wy = 0.03 * np.cos(0.03*t)
    wz = 0.02 * np.sin(0.02*t)

    return np.array([wx, wy, wz], dtype=float)


def propagate_quaternion(q, omega, dt) :

    """Propagate a Hamilton quaternion over dt assuming constant angular velocity.

    Parameters
    q : array_like, shape (4,)
        Current unit quaternion in scalar-first convention [qw, qx, qy, qz].
    omega : array_like, shape (3,)
        Body angular velocity [wx, wy, wz] in rad/s.
    dt : float
        Time step in seconds.

    Returns
    np.ndarray, shape (4,)
        Propagated and normalized quaternion [qw, qx, qy, qz].
    """

    omega = np.asarray(omega, dtype=float)
    omega_norm = np.linalg.norm(omega)

    theta = omega_norm * dt

    if theta > 1e-12:
        axis = omega/omega_norm
        dq = np.array([np.cos(theta / 2.0), *axis * np.sin(theta / 2.0)], dtype=float)

    else:
        dq = np.array([1.0, *0.5 * omega * dt], dtype=float)

    return quat_normalize(quat_multiply(q,dq))


def run_simulation(
    duration=200.0,
    dt=0.01,
    st_rate=1.0,
    sigma_v=1e-4,
    sigma_u=1e-5,
    sigma_st=1e-3,
    seed=42,
    save_path="data/sim_data.csv",
):
    """Simulate a 3D spacecraft slew maneuver with noisy Gyro (100 Hz) and Star Tracker (1 Hz).

    Parameters
    ----------
    duration : float, optional
        Total simulation duration in seconds (default: 200.0).
    dt : float, optional
        Simulation and gyroscope sampling period in seconds (default: 0.01).
    st_rate : float, optional
        Star Tracker measurement frequency in Hz (default: 1.0).
    sigma_v : float, optional
        Gyroscope Angular Random Walk noise density in rad/s/sqrt(Hz) (default: 1e-4).
    sigma_u : float, optional
        Gyroscope Rate Random Walk (bias instability) in rad/s^2/sqrt(Hz) (default: 1e-5).
    sigma_st : float, optional
        Star Tracker per-axis attitude noise standard deviation in rad (default: 1e-3).
    seed : int, optional
        Random seed for reproducibility (default: 42).
    save_path : str or None, optional
        Path to save the generated CSV dataset (default: "data/sim_data.csv").

    Returns
    -------
    dict
        Dictionary containing simulation time and ground-truth/sensor arrays:
        't', 'q_true', 'omega_true', 'b_true', 'omega_meas', 'q_st', 'st_valid'.
    """
    rng = np.random.default_rng(seed)

    t = np.arange(0.0, duration + dt / 2.0, dt)
    N = len(t)
    st_step = int(round(1.0 / (st_rate * dt)))

    # Pre-allocation
    q_true = np.zeros((N, 4), dtype=float)
    omega_true = np.zeros((N, 3), dtype=float)
    b_true = np.zeros((N, 3), dtype=float)
    omega_meas = np.zeros((N, 3), dtype=float)
    q_st = np.full((N, 4), np.nan, dtype=float)
    st_valid = np.zeros(N, dtype=int)

    # Initial conditions
    q_true[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    b_true[0] = np.array([0.005, -0.003, 0.002], dtype=float)

    for k in range(N):
        omega_true[k] = generate_true_omega(t[k])

        # Gyroscope measurement: true rate + bias + discrete ARW white noise
        gyro_noise = rng.normal(0.0, sigma_v / np.sqrt(dt), size=3)
        omega_meas[k] = omega_true[k] + b_true[k] + gyro_noise

        # Star Tracker measurement at st_rate (multiplicative attitude noise)
        if k % st_step == 0:
            st_valid[k] = 1
            dtheta = rng.normal(0.0, sigma_st, size=3)
            dq_noise = quat_normalize(np.array([1.0, *(0.5 * dtheta)], dtype=float))
            q_st[k] = quat_normalize(quat_multiply(q_true[k], dq_noise))

        # Propagate ground-truth attitude and gyroscope bias to step k + 1
        if k < N - 1:
            q_true[k + 1] = propagate_quaternion(q_true[k], omega_true[k], dt)
            bias_step = rng.normal(0.0, sigma_u * np.sqrt(dt), size=3)
            b_true[k + 1] = b_true[k] + bias_step

    if save_path is not None:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        table = np.column_stack(
            [t, q_true, omega_true, b_true, omega_meas, q_st, st_valid]
        )
        header = (
            "t,qw_true,qx_true,qy_true,qz_true,"
            "wx_true,wy_true,wz_true,"
            "bx_true,by_true,bz_true,"
            "wx_meas,wy_meas,wz_meas,"
            "qw_st,qx_st,qy_st,qz_st,st_valid"
        )
        np.savetxt(save_path, table, delimiter=",", header=header, comments="")

    return {
        "t": t,
        "q_true": q_true,
        "omega_true": omega_true,
        "b_true": b_true,
        "omega_meas": omega_meas,
        "q_st": q_st,
        "st_valid": st_valid,
    }

if __name__ == "__main__":
    data = run_simulation()

    assert len(data["t"]) == 20001, f"Expected 20001 samples, got {len(data['t'])}"
    assert np.sum(data["st_valid"]) == 201, f"Expected 201 ST measurements, got {np.sum(data['st_valid'])}"

    q_true_norms = np.linalg.norm(data["q_true"], axis=1)
    assert np.allclose(q_true_norms, 1.0), "q_true contains non-unit quaternions"


    valid_q_st = data["q_st"][data["st_valid"] == 1]
    q_st_norms = np.linalg.norm(valid_q_st, axis=1)
    assert np.allclose(q_st_norms, 1.0), "q_st contains non-unit quaternions"


    assert os.path.exists("data/sim_data.csv"), "CSV file data/sim_data.csv was not created"

    print("All simulator.py tests passed!")