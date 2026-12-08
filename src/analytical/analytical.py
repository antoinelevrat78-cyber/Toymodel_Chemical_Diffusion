import numpy as np


def analytical_solution(x, y, t, u, K, q, source=(0.0, 0.0)):
    K_x, K_y = K
    u_x, u_y = u
    x_c, y_c = source
    exponent = (
        -(x - x_c - u_x * t) ** 2 / (4 * K_x * t)
        -(y - y_c - u_y * t) ** 2 / (4 * K_y * t)
    )
    return q / (4 * np.pi * t * np.sqrt(K_x * K_y)) * np.exp(exponent)
