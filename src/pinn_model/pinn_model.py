import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("Plots", exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Utilisation de : {device}")

class FCN(nn.Module):
    def __init__(self, N_INPUT, N_OUTPUT, N_HIDDEN, N_LAYERS):
        super().__init__()
        activation = nn.Tanh
        self.fcs = nn.Sequential(*[nn.Linear(N_INPUT, N_HIDDEN), activation()])
        self.fch = nn.Sequential(*[layer for _ in range(N_LAYERS - 1) 
                                   for layer in (nn.Linear(N_HIDDEN, N_HIDDEN), activation())])
        self.fce = nn.Linear(N_HIDDEN, N_OUTPUT)
        self.n_output = N_OUTPUT
        
    def forward(self, x, y):
        xy = torch.cat([x, y], dim=1)
        xy = self.fcs(xy)
        xy = self.fch(xy)
        xy = self.fce(xy)
        if self.n_output == 1:
            return xy
        u = xy[:, 0:1]
        v = xy[:, 1:2]
        p = xy[:, 2:3]
        return u, v, p
    
torch.manual_seed(123)

# --- Architecture xPINN ---
model1 = FCN(2, 3, 40, 3).to(device) # Model for x <= Interface  
model2 = FCN(2, 3, 40, 3).to(device) # Model for x > Interface  

mu = 1.0 
mu_e = 1.0

# weights
alpha1 = 10.0  # Data
alpha2 = 1.0    # PDE 
alpha3 = 1.0    # BC
alpha4 = 15.0   # (u_avg)
alpha5 = 1.0    # Residu (R)

optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)

def grad(outputs, inputs):
    return torch.autograd.grad(outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=True)[0]

# --- interface adjustable(Ajustable) ---
Interface = 0.352 

# --- Colloc points ---
N_collocation = 6000
pts_collocation = torch.rand(N_collocation, 2, device=device, requires_grad=True)
x_c = pts_collocation[:, 0:1]
y_c = pts_collocation[:, 1:2]

# --- BC ---
x_b = torch.linspace(0, 1, 100).view(-1,1).requires_grad_(True).to(device)
y_b = torch.linspace(0, 1, 100).view(-1,1).requires_grad_(True).to(device)
zero_c = torch.zeros_like(x_b).requires_grad_(True).to(device)
one_c = torch.ones_like(x_b).requires_grad_(True).to(device)

# --- data ---
data = torch.load("brinkman_inverse_data_k_chg.pt")
p_max = data["p_meas"].abs().max()

x_d = data["x_d"].to(device)
y_d = data["y_d"].to(device)
u_meas = data["u_meas"].to(device)
v_meas = data["v_meas"].to(device)
p_meas = (data["p_meas"] / p_max).to(device)

# --- Geometric Interface ---
N_interface = 200
y_i_vals = torch.linspace(0, 1, N_interface, device=device).view(-1, 1)
x_i_vals = torch.full_like(y_i_vals, Interface)
x_i = x_i_vals.clone().detach().requires_grad_(True)
y_i = y_i_vals.clone().detach().requires_grad_(True)

# --- Fonction physique pour K (Transition STRICTEMENT fixée à x = 0.5) ---
def get_inv_K(x):
    return torch.where(x <= 0.5, torch.tensor(10.0**6, device=device), torch.tensor(10.0**-3, device=device))
# --- LOSS FUNCTION SUBDOMAIN 1 (x <= Interface) ---
def compute_loss_sub1(x_col, y_col, x_data, y_data):
    mask1_c = (x_col <= Interface).squeeze()
    mask1_d = (x_data <= Interface).squeeze()

    # Loss Data 1
    if mask1_d.sum() > 0:
        u_p1, v_p1, p_p1 = model1(x_data[mask1_d], y_data[mask1_d])
        loss_data_1 = torch.mean((u_p1 - u_meas[mask1_d])**2 + (v_p1 - v_meas[mask1_d])**2 + (p_p1 - p_meas[mask1_d])**2)
    else:
        loss_data_1 = torch.tensor(0.0, device=device)

    # Loss PDE 1
    if mask1_c.sum() > 0:
        xc1, yc1 = x_col[mask1_c], y_col[mask1_c]
        u1, v1, p1 = model1(xc1, yc1)
        inv_K1_c = get_inv_K(xc1)

        u1_x = grad(u1, xc1); u1_y = grad(u1, yc1)
        v1_x = grad(v1, xc1); v1_y = grad(v1, yc1)
        u1_xx = grad(u1_x, xc1); u1_yy = grad(u1_y, yc1)
        v1_xx = grad(v1_x, xc1); v1_yy = grad(v1_y, yc1)
        p1_x = grad(p1, xc1); p1_y = grad(p1, yc1)
        
        # p normalisation
        f_u1 = ((-mu_e * (u1_xx + u1_yy)) + ((mu * inv_K1_c) * u1)) / p_max + p1_x
        f_v1 = ((-mu_e * (v1_xx + v1_yy)) + ((mu * inv_K1_c) * v1)) / p_max + p1_y
        f_div1 = u1_x + v1_y 
        loss_pde_1 = torch.mean(f_u1**2 + f_v1**2 + f_div1**2)
    else:
        loss_pde_1 = torch.tensor(0.0, device=device)

    # Loss BC 1
    uy0_1, vy0_1, _ = model1(x_b[x_b <= Interface].view(-1, 1), zero_c[x_b <= Interface].view(-1, 1))  
    uy1_1, vy1_1, _ = model1(x_b[x_b <= Interface].view(-1, 1), one_c[x_b <= Interface].view(-1, 1)) 
    ux0_1, vx0_1, _ = model1(zero_c, y_b)
    lossBC_1 = torch.mean(uy0_1**2 + vy0_1**2) + torch.mean(uy1_1**2 + vy1_1**2) + torch.mean((ux0_1 - 1)**2 + vx0_1**2)

    # Interface Communication
    u1_i, v1_i, p1_i = model1(x_i, y_i)
    u2_i, v2_i, p2_i = model2(x_i, y_i)

    u_avg = (u1_i + u2_i.detach()) / 2.0
    v_avg = (v1_i + v2_i.detach()) / 2.0
    p_avg = (p1_i + p2_i.detach()) / 2.0
    loss_u_avg_1 = torch.mean((u1_i - u_avg)**2 + (v1_i - v_avg)**2 + (p1_i - p_avg)**2)

    # geometric residu
    inv_K_i = get_inv_K(x_i)
    
    u1_x = grad(u1_i, x_i); u1_y = grad(u1_i, y_i)
    v1_x = grad(v1_i, x_i); v1_y = grad(v1_i, y_i)
    u1_xx = grad(u1_x, x_i); u1_yy = grad(u1_y, y_i)
    v1_xx = grad(v1_x, x_i); v1_yy = grad(v1_y, y_i)
    p1_x = grad(p1_i, x_i); p1_y = grad(p1_i, y_i)
    f_u1_i = ((-mu_e * (u1_xx + u1_yy)) + ((mu * inv_K_i) * u1_i)) / p_max + p1_x
    f_v1_i = ((-mu_e * (v1_xx + v1_yy)) + ((mu * inv_K_i) * v1_i)) / p_max + p1_y
    f_div1_i = u1_x + v1_y 

    u2_x = grad(u2_i, x_i); u2_y = grad(u2_i, y_i)
    v2_x = grad(v2_i, x_i); v2_y = grad(v2_i, y_i)
    u2_xx = grad(u2_x, x_i); u2_yy = grad(u2_y, y_i)
    v2_xx = grad(v2_x, x_i); v2_yy = grad(v2_y, y_i)
    p2_x = grad(p2_i, x_i); p2_y = grad(p2_i, y_i)
    f_u2_i = (((-mu_e * (u2_xx + u2_yy)) + ((mu * inv_K_i) * u2_i)) / p_max + p2_x).detach()
    f_v2_i = (((-mu_e * (v2_xx + v2_yy)) + ((mu * inv_K_i) * v2_i)) / p_max + p2_y).detach()
    f_div2_i = (u2_x + v2_y).detach()

    loss_R_1 = torch.mean((f_u1_i - f_u2_i)**2 + (f_v1_i - f_v2_i)**2 + (f_div1_i - f_div2_i)**2)

    return (alpha1 * loss_data_1) + (alpha2 * loss_pde_1) + (alpha3 * lossBC_1) + (alpha4 * loss_u_avg_1) + (alpha5 * loss_R_1)


# --- LOSS FUNCTION SUBDOMAIN 2 (x > Interface) ---
def compute_loss_sub2(x_col, y_col, x_data, y_data):
    mask2_c = (x_col > Interface).squeeze()
    mask2_d = (x_data > Interface).squeeze()

    # Loss Data 2
    if mask2_d.sum() > 0:
        u_p2, v_p2, p_p2 = model2(x_data[mask2_d], y_data[mask2_d])
        loss_data_2 = torch.mean((u_p2 - u_meas[mask2_d])**2 + (v_p2 - v_meas[mask2_d])**2 + (p_p2 - p_meas[mask2_d])**2)
    else:
        loss_data_2 = torch.tensor(0.0, device=device)

    # Loss PDE 2
    if mask2_c.sum() > 0:
        xc2, yc2 = x_col[mask2_c], y_col[mask2_c]
        u2, v2, p2 = model2(xc2, yc2)
        inv_K2_c = get_inv_K(xc2)

        u2_x = grad(u2, xc2); u2_y = grad(u2, yc2)
        v2_x = grad(v2, xc2); v2_y = grad(v2, yc2)
        u2_xx = grad(u2_x, xc2); u2_yy = grad(u2_y, yc2)
        v2_xx = grad(v2_x, xc2); v2_yy = grad(v2_y, yc2)
        p2_x = grad(p2, xc2); p2_y = grad(p2, yc2)
        
        # p normalisation
        f_u2 = ((-mu_e * (u2_xx + u2_yy)) + ((mu * inv_K2_c) * u2)) / p_max + p2_x
        f_v2 = ((-mu_e * (v2_xx + v2_yy)) + ((mu * inv_K2_c) * v2)) / p_max + p2_y
        f_div2 = u2_x + v2_y 
        loss_pde_2 = torch.mean(f_u2**2 + f_v2**2 + f_div2**2)
    else:
        loss_pde_2 = torch.tensor(0.0, device=device)

    # Loss BC 2
    uy0_2, vy0_2, _ = model2(x_b[x_b > Interface].view(-1, 1), zero_c[x_b > Interface].view(-1, 1))  
    uy1_2, vy1_2, _ = model2(x_b[x_b > Interface].view(-1, 1), one_c[x_b > Interface].view(-1, 1)) 
    _, _, p1_2 = model2(one_c, y_b) 
    lossBC_2 = torch.mean(uy0_2**2 + vy0_2**2) + torch.mean(uy1_2**2 + vy1_2**2) + torch.mean(p1_2**2)

    # Interface Communication
    u1_i, v1_i, p1_i = model1(x_i, y_i)
    u2_i, v2_i, p2_i = model2(x_i, y_i)

    u_avg = (u1_i.detach() + u2_i) / 2.0
    v_avg = (v1_i.detach() + v2_i) / 2.0
    p_avg = (p1_i.detach() + p2_i) / 2.0
    loss_u_avg_2 = torch.mean((u2_i - u_avg)**2 + (v2_i - v_avg)**2 + (p2_i - p_avg)**2)

    # geometric residu
    inv_K_i = get_inv_K(x_i)

    u1_x = grad(u1_i, x_i); u1_y = grad(u1_i, y_i)
    v1_x = grad(v1_i, x_i); v1_y = grad(v1_i, y_i)
    u1_xx = grad(u1_x, x_i); u1_yy = grad(u1_y, y_i)
    v1_xx = grad(v1_x, x_i); v1_yy = grad(v1_y, y_i)
    p1_x = grad(p1_i, x_i); p1_y = grad(p1_i, y_i)
    f_u1_i = (((-mu_e * (u1_xx + u1_yy)) + ((mu * inv_K_i) * u1_i)) / p_max + p1_x).detach()
    f_v1_i = (((-mu_e * (v1_xx + v1_yy)) + ((mu * inv_K_i) * v1_i)) / p_max + p1_y).detach()
    f_div1_i = (u1_x + v1_y).detach()

    u2_x = grad(u2_i, x_i); u2_y = grad(u2_i, y_i)
    v2_x = grad(v2_i, x_i); v2_y = grad(v2_i, y_i)
    u2_xx = grad(u2_x, x_i); u2_yy = grad(u2_y, y_i)
    v2_xx = grad(v2_x, x_i); v2_yy = grad(v2_y, y_i)
    p2_x = grad(p2_i, x_i); p2_y = grad(p2_i, y_i)
    f_u2_i = ((-mu_e * (u2_xx + u2_yy)) + ((mu * inv_K_i) * u2_i)) / p_max + p2_x
    f_v2_i = ((-mu_e * (v2_xx + v2_yy)) + ((mu * inv_K_i) * v2_i)) / p_max + p2_y
    f_div2_i = u2_x + v2_y

    loss_R_2 = torch.mean((f_u1_i - f_u2_i)**2 + (f_v1_i - f_v2_i)**2 + (f_div2_i - f_div1_i)**2)

    return (alpha1 * loss_data_2) + (alpha2 * loss_pde_2) + (alpha3 * lossBC_2) + (alpha4 * loss_u_avg_2) + (alpha5 * loss_R_2)



def saveplot(it):
    model1.eval(); model2.eval()
    with torch.no_grad():
        grid_x, grid_y = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100))
        x_plot = torch.tensor(grid_x.flatten(), dtype=torch.float32).view(-1, 1).to(device)
        y_plot = torch.tensor(grid_y.flatten(), dtype=torch.float32).view(-1, 1).to(device)
        
        mask1_p = (x_plot <= Interface).squeeze()
        mask2_p = (x_plot > Interface).squeeze()
        
        u_plot, v_plot, p_plot = torch.zeros_like(x_plot), torch.zeros_like(x_plot), torch.zeros_like(x_plot)
        
        u_plot[mask1_p], v_plot[mask1_p], p_plot[mask1_p] = model1(x_plot[mask1_p], y_plot[mask1_p])
        u_plot[mask2_p], v_plot[mask2_p], p_plot[mask2_p] = model2(x_plot[mask2_p], y_plot[mask2_p])
        
        inv_K_plot = get_inv_K(x_plot)
        K_plot = 1.0 / inv_K_plot

        U = u_plot.cpu().numpy().reshape(100, 100)
        V = v_plot.cpu().numpy().reshape(100, 100)
        P = p_plot.cpu().numpy().reshape(100, 100)
        K = K_plot.cpu().numpy().reshape(100, 100)
        Velocity = np.sqrt(U**2 + V**2)

        fig, axs = plt.subplots(1, 3, figsize=(18, 5))
        
        # 1. Perméabilité
        im0 = axs[0].contourf(grid_x, grid_y, np.log10(K), cmap='jet', levels=50)
        axs[0].set_title("Permeability log10(K)")
        fig.colorbar(im0, ax=axs[0])
        
        # 2. Vitesse + Points de mesure rouges
        im1 = axs[1].contourf(grid_x, grid_y, Velocity, cmap='jet', levels=50)
        # --- AJOUT DES POINTS ROUGES ---
        # s=10 gère la taille des points, alpha=0.6 les rend légèrement transparents pour voir la vitesse dessous
        axs[1].scatter(x_d.cpu().numpy(), y_d.cpu().numpy(), color='red', s=10, alpha=0.6, label='Mesures', edgecolors='none')
        axs[1].set_title("Norme de la Vitesse ||U||")
        axs[1].legend(loc='upper right') # Ajoute une petite légende propre
        fig.colorbar(im1, ax=axs[1])
        
        # 3. Pression
        im2 = axs[2].contourf(grid_x, grid_y, P, cmap='jet', levels=50)
        axs[2].set_title("Pression P (Normalisée)")
        fig.colorbar(im2, ax=axs[2])
        
        # Ajustement des axes et frontières graphiques pour chaque subplot
        for ax in axs:
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            
        plt.tight_layout()
        plt.savefig(f"Plots2/pinn_step_{it}.png")
        plt.close()

# --- Boucle Adam Parallèle ---
for epoch in range(10001):
    optimizer1.zero_grad()
    loss1 = compute_loss_sub1(x_c, y_c, x_d, y_d)
    loss1.backward()
    optimizer1.step()
    
    optimizer2.zero_grad()
    loss2 = compute_loss_sub2(x_c, y_c, x_d, y_d)
    loss2.backward()
    optimizer2.step()
    
    if epoch % 500 == 0:
        total_loss = loss1.item() + loss2.item()
        print(f"Epoch {epoch} | Loss M1: {loss1.item():.4f} | Loss M2: {loss2.item():.4f} | Total: {total_loss:.4f}")
        pts_collocation = torch.rand(N_collocation, 2, device=device, requires_grad=True)
        x_c = pts_collocation[:, 0:1]
        y_c = pts_collocation[:, 1:2]
    
    if epoch % 500 == 0:
        saveplot(epoch)
