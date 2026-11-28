import numpy as np

def quat_normalize(q) :

    """Normalize a Hamilton quaternion to unit norm.

    Parameters
    
    q : array_like, shape (4,)
        Quaternion in scalar-first convention [qw, qx, qy, qz].

    Returns
    
    np.ndarray, shape (4,)
        Unit-norm quaternion [qw, qx, qy, qz].
    """

    q = np.asarray(q, dtype=float)

    norm = np.linalg.norm(q)

    if norm < 1e-12:
        raise ValueError("Cannot normalize a zero-norm quaternion.")

    return q/norm


def quat_conjugate(q) :

    """Calculate the conjugate of the quaternion.
    
        Parameters
        
        q : array_like, shape (4,)
            Quaternion in scalar-first convention [qw, qx, qy, qz].
    
        Returns
        
        np.ndarray, shape (4,)
            Conjugate quaternion [qw, -qx, -qy, -qz].
        """

    q = np.asarray(q, dtype=float)

    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_multiply(q1,q2) :

    """Compute the Hamilton product of two scalar-first quaternions (q1 ⊗ q2).

    Parameters
    q1 : array_like, shape (4,)
        First quaternion in scalar-first convention [qw, qx, qy, qz].
    q2 : array_like, shape (4,)
        Second quaternion in scalar-first convention [qw, qx, qy, qz].

    Returns
    np.ndarray, shape (4,)
        Hamilton product quaternion [qw, qx, qy, qz].
    """

    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)

    w = q1[0]*q2[0] - q1[1]*q2[1] - q1[2]*q2[2] - q1[3]*q2[3]
    x = q1[0]*q2[1] + q1[1]*q2[0] + q1[2]*q2[3] - q1[3]*q2[2]
    y = q1[0]*q2[2] - q1[1]*q2[3] + q1[2]*q2[0] + q1[3]*q2[1]
    z = q1[0]*q2[3] + q1[1]*q2[2] - q1[2]*q2[1] + q1[3]*q2[0]

    return np.array([w, x, y, z], dtype=float)


def skew_symmetric(v) :

    """Build the 3x3 skew-symmetric (cross-product) matrix of a 3D vector.

    Parameters
    v : array_like, shape (3,)
        3D vector [vx, vy, vz].

    Returns
    np.ndarray, shape (3, 3)
        Skew-symmetric matrix [v]_x such that [v]_x @ u == cross(v, u).
    """

    vx, vy, vz = np.asarray(v, dtype=float)

    return np.array([[0, -vz, vy],[vz, 0, -vx],[-vy, vx, 0]], dtype=float)


def quat_to_euler(q) :

    """Convert a scalar-first Hamilton quaternion to Z-Y-X Euler angles.

    Parameters
    q : array_like, shape (4,)
        Quaternion in scalar-first convention [qw, qx, qy, qz].

    Returns
    np.ndarray, shape (3,)
        Euler angles [roll, pitch, yaw] in radians (intrinsic Z-Y-X sequence).
    """

    qw, qx, qy, qz = quat_normalize(q)

    sinr_cosp = 2 * (qw*qx + qy*qz)
    cosr_cosp = 1 - 2*(qx*qx + qy*qy)
    siny_cosp = 2 * (qw*qz + qx*qy)
    cosy_cosp = 1 - 2*(qy*qy + qz*qz)

    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)

    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))

    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw], dtype=float)


if __name__ == "__main__":
    # 1. Test quat_normalize
    q_raw = np.array([1.0, 2.0, 3.0, 4.0])
    q_unit = quat_normalize(q_raw)
    assert np.isclose(np.linalg.norm(q_unit), 1.0), "Quaternion is not unit norm"

    # 2. Test quat_multiply and quat_conjugate (q ⊗ q* == [1, 0, 0, 0])
    q_id = quat_multiply(q_unit, quat_conjugate(q_unit))
    assert np.allclose(q_id, [1.0, 0.0, 0.0, 0.0]), "q ⊗ q* did not yield identity"

    # 3. Test skew_symmetric ([v]_x @ u == v x u)
    v = np.array([1.0, 2.0, 3.0])
    u = np.array([4.0, -5.0, 6.0])
    assert np.allclose(skew_symmetric(v) @ u, np.cross(v, u)), "Skew-symmetric mismatch"

    # 4. Test quat_to_euler (pure +90 deg Yaw rotation around Z)
    theta = np.pi / 2.0
    q_yaw = np.array([np.cos(theta / 2.0), 0.0, 0.0, np.sin(theta / 2.0)])
    euler = quat_to_euler(q_yaw)
    assert np.allclose(euler, [0.0, 0.0, theta]), f"Expected [0, 0, pi/2], got {euler}"

    print("All utils.py tests passed!")