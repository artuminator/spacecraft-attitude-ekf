import numpy as np
from utils import quat_multiply, quat_conjugate, quat_normalize, skew_symmetric
from simulator import propagate_quaternion

class AttitudeMEKF:

    """Multiplicative Extended Kalman Filter (MEKF) for 3D spacecraft attitude and gyro bias estimation."""

    def __init__(self, q0, b0, P0, sigma_v, sigma_u, sigma_st) :

        """Initialize the AttitudeMEKF filter state, covariance, and noise parameters.

        Parameters
        q0 : array_like, shape (4,)
        Initial attitude quaternion estimate [qw, qx, qy, qz].
        b0 : array_like, shape (3,)
        Initial gyroscope bias estimate [bx, by, bz] in rad/s.
        P0 : array_like, shape (6, 6)
        Initial error-state covariance matrix.
        sigma_v : float
        Gyroscope Angular Random Walk noise density in rad/s/sqrt(Hz).
        sigma_u : float
        Gyroscope Rate Random Walk (bias instability) in rad/s^2/sqrt(Hz).
        sigma_st : float
        Star Tracker per-axis attitude noise standard deviation in rad.
        """
            
        self.q = quat_normalize(q0)

        self.b = np.array(b0, dtype=float).copy()

        self.P = np.array(P0, dtype=float).copy()

        self.sigma_v = float(sigma_v)
        self.sigma_u = float(sigma_u)

        self.R = sigma_st*sigma_st * np.eye(3, dtype=float)


    def predict(self, omega_meas, dt) :

        """Propagate the nominal attitude quaternion and error-state covariance.

        Parameters
        omega_meas : array_like, shape (3,)
            Measured body angular velocity from the gyroscope [wx, wy, wz] in rad/s.
        dt : float
            Time step in seconds.
        """

        omega_meas = np.asarray(omega_meas, dtype=float)
        omega_hat = omega_meas - self.b

        self.q = propagate_quaternion(self.q, omega_hat, dt)

        F = np.eye(6, dtype=float)
        I3 = np.eye(3, dtype=float)
        F[0:3, 0:3] = I3 - skew_symmetric(omega_hat) * dt
        F[0:3, 3:6] = -I3 * dt

        Q = np.zeros((6, 6), dtype=float)
        sv2 = self.sigma_v ** 2
        su2 = self.sigma_u ** 2
        Q[0:3, 0:3] = (sv2 * dt + (1.0 / 3.0) * su2 * (dt ** 3)) * I3
        Q[0:3, 3:6] = -0.5 * su2 * (dt ** 2) * I3
        Q[3:6, 0:3] = -0.5 * su2 * (dt ** 2) * I3
        Q[3:6, 3:6] = (su2 * dt) * I3

        self.P = F @ self.P @ F.T + Q


    def update(self, q_st):
        """Update the nominal state and error-state covariance with a Star Tracker measurement.

        Parameters
        q_st : array_like, shape (4,)
            Measured attitude quaternion from the Star Tracker [qw, qx, qy, qz].
        """
        q_st = quat_normalize(q_st)

        # Multiplicative attitude residual (handle quaternion double cover)
        dq_meas = quat_multiply(quat_conjugate(self.q), q_st)
        if dq_meas[0] < 0.0:
            dq_meas = -dq_meas

        # 3D innovation vector
        y = 2.0 * dq_meas[1:4]

        # Observation matrix H = [I_3, 0_3x3]
        H = np.zeros((3, 6), dtype=float)
        H[0:3, 0:3] = np.eye(3, dtype=float)

        # Innovation covariance and Kalman gain
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        # Error-state estimate
        dx = K @ y
        dtheta = dx[0:3]
        db = dx[3:6]

        # Inject error into nominal state (multiplicative attitude, additive bias)
        dq = quat_normalize(np.array([1.0, *(0.5 * dtheta)], dtype=float))
        self.q = quat_normalize(quat_multiply(self.q, dq))
        self.b = self.b + db

        # Covariance update in Joseph form for numerical stability
        I_KH = np.eye(6, dtype=float) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

if __name__ == "__main__":
    from simulator import run_simulation

    dt = 0.01
    sigma_v = 1e-4
    sigma_u = 1e-5
    sigma_st = 1e-3

    # Simulazione rapida di 50 s senza sovrascrivere il CSV principale
    data = run_simulation(
        duration=50.0,
        dt=dt,
        sigma_v=sigma_v,
        sigma_u=sigma_u,
        sigma_st=sigma_st,
        save_path=None,
    )

    # Inizializzazione con errore iniziale di assetto (~5 deg per asse) e bias stimato a zero
    init_err = np.deg2rad([5.0, -5.0, 5.0])
    dq_init = quat_normalize(np.array([1.0, *(0.5 * init_err)], dtype=float))
    q0 = quat_normalize(quat_multiply(data["q_true"][0], dq_init))
    b0 = np.zeros(3, dtype=float)
    P0 = np.diag([0.1**2, 0.1**2, 0.1**2, 0.01**2, 0.01**2, 0.01**2])

    ekf = AttitudeMEKF(q0, b0, P0, sigma_v, sigma_u, sigma_st)

    N = len(data["t"])
    for k in range(N):
        if k > 0:
            ekf.predict(data["omega_meas"][k - 1], dt)
        if data["st_valid"][k] == 1:
            ekf.update(data["q_st"][k])

    # 1. Verifica norma unitaria del quaternione stimato
    assert np.isclose(np.linalg.norm(ekf.q), 1.0), "Estimated quaternion is not unit norm"

    # 2. Verifica simmetria e definitezza positiva di P
    assert np.allclose(ekf.P, ekf.P.T), "Covariance matrix P is not symmetric"
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0.0), "Covariance matrix P is not positive definite"

    # 3. Verifica convergenza dell'errore d'assetto (< 0.5 deg) e del bias (< 5e-4 rad/s)
    dq_err = quat_multiply(quat_conjugate(data["q_true"][-1]), ekf.q)
    if dq_err[0] < 0.0:
        dq_err = -dq_err
    att_err_deg = np.rad2deg(2.0 * np.linalg.norm(dq_err[1:4]))
    bias_err = np.linalg.norm(ekf.b - data["b_true"][-1])

    assert att_err_deg < 0.5, f"Attitude error too large: {att_err_deg:.3f} deg"
    assert bias_err < 5e-4, f"Bias error too large: {bias_err:.6f} rad/s"

    print(
        f"All ekf.py tests passed! "
        f"(Final attitude error: {att_err_deg:.4f} deg, bias error: {bias_err:.6f} rad/s)"
    )