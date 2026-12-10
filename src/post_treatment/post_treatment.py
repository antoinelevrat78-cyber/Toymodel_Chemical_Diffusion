from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_inversion(x, y, reference, prediction, points, output_path=None):
    if output_path is None:
        output_path = Path(__file__).resolve().parents[2] / "out" / "pinn_inversion.png"
    else:
        output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reference = reference.reshape(x.shape)
    prediction = prediction.reshape(x.shape)
    error = np.abs(prediction - reference)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))

    for axis, values, title in zip(
        axes,
        (reference, prediction, error),
        ("Analytical concentration", "PINN concentration", "Absolute error"),
    ):
        contour = axis.contourf(x, y, values, levels=40, cmap="viridis")
        axis.scatter(points[:, 0], points[:, 1], s=8, c="red", alpha=0.5)
        axis.set(xlabel="x", ylabel="y", title=title)
        figure.colorbar(contour, ax=axis)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path
