import numpy as np

from src.analytical.analytical import analytical_solution
from src.pinn_model.pinn_model import predict_concentration, train_pinn
from src.post_treatment.post_treatment import plot_inversion


def main():
    true_velocity = (1.0, 0.5)
    true_diffusivity = (0.25, 0.5)
    source_strength = 1.0
    source = (0.0, 0.0)
    domain_bounds = (-3.0, 3.0, -3.0, 3.0)
    time_bounds = (0.4, 2.0)

    x_values = np.linspace(domain_bounds[0], domain_bounds[1], 40)
    y_values = np.linspace(domain_bounds[2], domain_bounds[3], 40)
    times = np.linspace(*time_bounds, 8)
    
    x_grid, y_grid, time_grid = np.meshgrid(x_values, y_values, times, indexing="xy")
    all_points = np.column_stack((x_grid.ravel(), y_grid.ravel(), time_grid.ravel()))
    rng = np.random.default_rng(123)
    sample_indices = rng.choice(len(all_points), size=80, replace=False)
    sample_points = all_points[sample_indices]
    sample_values = analytical_solution(
        sample_points[:, 0],
        sample_points[:, 1],
        sample_points[:, 2],
        true_velocity,
        true_diffusivity,
        source_strength,
        source,
    )

    model, parameters, concentration_scale = train_pinn(
        sample_points,
        sample_values,
        domain_bounds,
        time_bounds,
    )
    print("Estimated parameters:")
    for name, value in parameters.items():
        print(f"  {name}: {value:.4f}")


    plot_time = 1.0
    x, y = np.meshgrid(x_values, y_values)
    sample_time = times[np.argmin(np.abs(times - plot_time))]
    plot_samples = sample_points[np.isclose(sample_points[:, 2], sample_time)]
    prediction_points = np.column_stack( (x.ravel(), y.ravel(), np.full(x.size, plot_time)) )
    prediction = predict_concentration(model, prediction_points, concentration_scale)
    reference = analytical_solution(
        x,
        y,
        plot_time,
        true_velocity,
        true_diffusivity,
        source_strength,
        source,
    )
    output_path = plot_inversion( x, y, reference, prediction, plot_samples )
    print(f"Comparison plot saved to {output_path}")


if __name__ == "__main__":
    main()
