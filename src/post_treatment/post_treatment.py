from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_solution(x, y, concentration, output_path=None):
    if output_path is None:
        output_path = Path(__file__).resolve().parents[2] / "out" / "analytical_solution.png"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(8, 6))
    contour = axis.contourf(x, y, concentration, levels=50, cmap="viridis")
    figure.colorbar(contour, ax=axis, label="Concentration")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title("Analytical diffusion-advection solution")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path