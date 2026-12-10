import numpy as np
import torch
from torch import nn

class InversePINN(nn.Module):
    def __init__(self, domain_bounds, time_bounds, hidden_size=32):
        super().__init__()
        self.register_buffer(
            "input_min",
            torch.tensor(
                [domain_bounds[0], domain_bounds[2], time_bounds[0]],dtype=torch.float32,),
            )
        
        self.register_buffer( 
            "input_scale", 
            torch.tensor(
                [
                    domain_bounds[1] - domain_bounds[0],
                    domain_bounds[3] - domain_bounds[2],
                    time_bounds[1] - time_bounds[0],
                ], dtype=torch.float32, ),
            )

        n_input = 3
        n_output = 1
        n_layers=3
        activation = nn.Tanh

        self.fcs = nn.Sequential(*[nn.Linear(n_input, hidden_size), activation()])
        self.fch = nn.Sequential( *[ layer for _ in range(n_layers - 1)
                for layer in (nn.Linear(hidden_size, hidden_size), activation())])
        self.fce = nn.Linear(hidden_size, n_output)

        self.log_diffusivity = nn.Parameter(torch.log(torch.tensor([0.5, 0.5])))
        self.velocity = nn.Parameter(torch.zeros(2))

    def forward(self, points):
        normalized = 2 * (points - self.input_min) / self.input_scale - 1
        out = self.fcs(normalized)
        out = self.fch(out)
        out = self.fce(out)
        return out

    @property
    def diffusivity(self):
        return self.log_diffusivity.exp()


def grad(outputs, inputs):
    return torch.autograd.grad( outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=True, )[0]

def train_pinn(
    points,
    concentrations,
    domain_bounds,
    time_bounds,
    epochs=8000,
    collocation_count=2048,
    seed=123,
):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    points = torch.as_tensor(points, dtype=torch.float32, device=device)
    concentration_scale = float(np.max(concentrations))

    measurements = torch.as_tensor(
        concentrations.reshape(-1, 1) / concentration_scale,
        dtype=torch.float32,
        device=device,
    )
    model = InversePINN(domain_bounds, time_bounds).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x_min, x_max, y_min, y_max = domain_bounds
    t_min, t_max = time_bounds

    collocation = torch.rand(collocation_count, 3, device=device)
    collocation[:, 0] = x_min + (x_max - x_min) * collocation[:, 0]
    collocation[:, 1] = y_min + (y_max - y_min) * collocation[:, 1]
    collocation[:, 2] = t_min + (t_max - t_min) * collocation[:, 2]
    collocation.requires_grad_(True)
    
    time_scale = t_max - t_min

    for epoch in range(epochs):
        prediction = model(points)
        data_loss = torch.mean((prediction - measurements) ** 2)

        concentration = model(collocation)
        first_derivatives = grad(concentration, collocation)
        u_x = first_derivatives[:, 0:1]
        u_y = first_derivatives[:, 1:2]
        u_t = first_derivatives[:, 2:3]

        u_xx = grad(u_x, collocation)[:, 0:1]
        u_yy = grad(u_y, collocation)[:, 1:2]
        
        diffusivity = model.diffusivity
        velocity = model.velocity
        residual = (
            u_t
            - diffusivity[0] * u_xx
            - diffusivity[1] * u_yy
            + velocity[0] * u_x
            + velocity[1] * u_y
        )
        physics_loss = torch.mean(residual**2) * time_scale**2
        loss = data_loss + physics_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0 or epoch == epochs - 1:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"data: {data_loss.item():.4g} | physics: {physics_loss.item():.4g}"
            )

    parameters = {
        "K_x": model.diffusivity[0].item(),
        "K_y": model.diffusivity[1].item(),
        "u_x": model.velocity[0].item(),
        "u_y": model.velocity[1].item(),
    }
    return model, parameters, concentration_scale


def predict_concentration(model, points, concentration_scale):
    device = next(model.parameters()).device
    points = torch.as_tensor(points, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        return (model(points).cpu().numpy().reshape(-1) * concentration_scale)
