import numpy as np

from src.analytical.analytical import analytical_solution
from src.post_treatment.post_treatment import plot_solution


def main():
    u = (1.0, 0.5)
    K = (0.25, 0.5)
    q = 1.0
    t = 1.0

    x_min, x_max = -5.0, 5.0
    y_min, y_max = -5.0, 5.0
    grid_points = 201
    x_values = np.linspace(x_min, x_max, grid_points)
    y_values = np.linspace(y_min, y_max, grid_points)
    x, y = np.meshgrid(x_values, y_values)

    concentration = analytical_solution(x, y, t, u, K, q)
    output_path = plot_solution(x, y, concentration)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
