# PINN Model to Simulate diffusion  

## Goal
This Code is a simplified model to simulate, on a neural network the diffusion-advection equation, on a 2 dimentionnal plane. 

## Equation:
$$\frac{\partial C}{\partial t} = \nabla \cdot (k \nabla C) - \nabla \cdot (\mathbf{u} C) + S$$

## Solution 2D analytique

$$C(x, y, t) = \frac{q}{4\pi t \sqrt{K_x K_y}} \exp\!\left( -\frac{(x - x_c - u_x t)^2}{4 K_x t} - \frac{(y - y_c - u_y t)^2}{4 K_y t} \right), \quad t > 0$$

#### Hypothèses
* Domaine infini ($\mathbb{R}^2$).
* Coefficients de diffusion $K_x, K_y > 0$ homogènes (espace) et constants (temps).
* Champ de vent uniforme $\mathbf{u} = (u_x, u_y)$ constant (espace et temps).
* Source instantanée de masse $q$ injectée en $(x_c, y_c)$ à $t = 0$ ($C(x,y,0^+) = q\,\delta(x-x_c)\delta(y-y_c)$.
* conservation de la masse $q$.

## Run the analytical solution

Install the dependencies, set `u`, `K`, `q`, the time, and the domain dimensions
in `src/main.py`, then run:

```bash
python main.py
```

The concentration plot is saved to `out/analytical_solution.png`. `K` can be a
single isotropic diffusion value or a pair `(K_x, K_y)`.


## References:
- **INERIS:**   [Dispersion atmosphérique](https://www.ineris.fr/sites/default/files/contribution/Documents/Dispersion%20atmosph%C3%A9rique%20%28m%C3%A9canismes%20et%20outils%20de%20calcul%29%20%20-%20OMEGA%2012%20v2.pdf)

- **IRSN**      [Les modèles de dispersion atmosphérique](https://sfrp.asso.fr/wp-content/uploads/2021/11/2017-02-02-MATHIEU-A-1.pdf)




```text   
├── README.md
├── config.json
├── out
└── src
    ├── analytical
    │   └── analytical.py       model to compute analytical solution 
    ├── main.py
    ├── pinn_model
    │   └── pinn_model.py       Main Model
    └── tests
```
