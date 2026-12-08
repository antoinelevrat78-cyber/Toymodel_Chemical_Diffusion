# PINN Model to Simulate diffusion  

## Goal
This Code is a simplified model to simulate, on a neural network the diffusion-advection equation, on a 2 dimentionnal plane. 

## Equation:
$$\frac{\partial C}{\partial t} = \nabla \cdot (k \nabla C) - \nabla \cdot (\mathbf{u} C) + S$$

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
