# PINN inversion for diffusion-advection

## Goal
Estimate the two diffusion coefficients and the uniform wind velocity from sparse concentration samples. The samples are generated from the analytical solution; the PINN fits those data while enforcing the diffusion-advection equation.

## Equation:
$$\frac{\partial C}{\partial t} = \nabla \cdot (k \nabla C) - \nabla \cdot (\mathbf{u} C) + S$$

For constant diffusion and velocity, the model uses:

$$C(x, y, t) = \frac{q}{4\pi t \sqrt{K_x K_y}} \exp\!\left( -\frac{(x - x_c - u_x t)^2}{4 K_x t} - \frac{(y - y_c - u_y t)^2}{4 K_y t} \right), \quad t > 0$$

The source location and strength are assumed known. The PINN estimates $K_x$, $K_y$, $u_x$, and $u_y$.

## Run the inversion

Run from the repository root:

```bash
python main.py
```

The script samples the analytical solution at multiple positions and times,
trains the PINN, prints the estimated parameters, and saves a comparison plot to
`out/pinn_inversion.png`.


## References:
- **INERIS:**   [Dispersion atmosphérique](https://www.ineris.fr/sites/default/files/contribution/Documents/Dispersion%20atmosph%C3%A9rique%20%28m%C3%A9canismes%20et%20outils%20de%20calcul%29%20%20-%20OMEGA%2012%20v2.pdf)

- **IRSN**      [Les modèles de dispersion atmosphérique](https://sfrp.asso.fr/wp-content/uploads/2021/11/2017-02-02-MATHIEU-A-1.pdf)




```text   
├── README.md
├── out
│   └──results.png
└── src
    ├── analytical
    │   └── analytical.py       model to compute analytical solution 
    ├── main.py
    ├── pinn_model
    │   └── pinn_model.py       Main Model
    └── tests
```
