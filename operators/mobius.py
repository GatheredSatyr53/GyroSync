import numpy as np


def gyro_map_operator_u(dOmega, OmegaL, dt):
    half_dt = dt / 2

    if dOmega == OmegaL or dOmega == -OmegaL:
        # При D² = 0 квадрат генератора G равен нулю, поэтому exp(tG) = I + tG.
        ast = dOmega * half_dt
        bst = OmegaL * half_dt
        return np.array([[1 + bst, ast], [-ast, 1 - bst]])

    discriminant = (OmegaL - dOmega) * (OmegaL + dOmega)
    if discriminant > 0:
        rate = np.sqrt(discriminant)
        theta = rate * half_dt
        ct = np.cosh(theta)
        scale = half_dt if theta == 0 else np.sinh(theta) / rate
    else:
        rate = np.sqrt(-discriminant)
        theta = rate * half_dt
        ct = np.cos(theta)
        scale = half_dt if theta == 0 else np.sin(theta) / rate

    ast = dOmega * scale
    bst = OmegaL * scale
    return np.array([[ct + bst, ast], [-ast, ct - bst]])


def gyro_rotation_number_u(omega_b, T_b, omega_l, omega, N, K=64):
    dt = T_b / (2 * K)
    half_period_maps = (
        gyro_map_operator_u(omega + omega_b, omega_l, dt),
        gyro_map_operator_u(omega - omega_b, omega_l, dt),
    )

    # Однородные координаты [числитель, знаменатель] сохраняют точку u = ∞.
    point = np.array([0.0, 1.0])
    phi_prev = phi_lift = phi0 = 0.0
    Ntrans = round(0.2 * N)

    for k in range(1, N + 1):
        for matrix in half_period_maps:
            for _ in range(K):
                point = matrix @ point
                point /= np.max(np.abs(point))
                x, y = point
                phi = np.arctan2(2 * x * y, y * y - x * x)
                delta = phi - phi_prev
                phi_lift += np.arctan2(np.sin(delta), np.cos(delta))
                phi_prev = phi
        if k == Ntrans:
            phi0 = phi_lift

    return (phi_lift - phi0) / (2 * np.pi * (N - Ntrans))


def mobius(M, u):
    matrix = np.asarray(M)
    return (matrix[0, 0] * u + matrix[0, 1]) / (matrix[1, 0] * u + matrix[1, 1])
