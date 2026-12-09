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
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]

