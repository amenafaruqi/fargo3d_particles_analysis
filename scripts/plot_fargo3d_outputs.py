import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# plt.rcParams.update({
#     "text.usetex": True,
#     "font.family": "Helvetica",
#     "text.latex.preamble": r"\usepackage{sfmath}"
# })

wd = "/scratch/af846/outputs/fargo3d_particles/"
sim = "test_sim_gpu"
o = 99

# Read params file
params_file = f'{wd+sim}/variables.par'
params_dict = {}

# Load model params into dict
param_lines = open(params_file).readlines()
for line in param_lines:
    if line.split():
        param_label, param_value = line.split()[0:2]
        params_dict.update([(param_label, param_value)])

nphi = int(params_dict['NX'])
nrad = int(params_dict['NY'])
n_part = int(params_dict['NBPART'])
dt = float(params_dict['DT'])
ninterm = int(params_dict['NINTERM'])
ntot = int(params_dict['NTOT'])
omegaframe = float(params_dict['OMEGAFRAME'])

# columns: 0 id, 1 r, 2 phi, 3 v_r, 4 v_phi, 5 a (code units), 6 a (cm), 7 St, 8 mass (code units), 9 grains represented, 10 alive
particles = np.load(f'{wd+sim}/particles{o}.npy')   # sufix is timestep
sigma_gas = np.fromfile(f"{wd+sim}/gasdens{o}.dat").reshape(nrad,nphi)

r, a_cm, St, m = particles[:, 1], particles[:, 6], particles[:, 7], particles[:, 8]
fig, ax = plt.subplots(figsize=(15, 5), ncols=3)

# ============ Gas density ============
phi = np.linspace(0,2*np.pi,nphi)
r_cells = np.loadtxt(f'{wd+sim}/domain_y.dat')[3:-3]             # ignore ghost cells
r = np.array([(r_cells[n]*r_cells[n+1])**0.5 for n in range(len(r_cells)-1)])
R, PHI= np.meshgrid(r,phi)
X = R*np.cos(PHI)
Y = R*np.sin(PHI)

ax[0].set_facecolor("k")
gas_contour = ax[0].contourf(X,Y, np.log10(sigma_gas.T), vmin=-5.1, vmax=-2.8, levels=10)
ax[0].set_title("Gas density")
cbar0 = fig.colorbar(gas_contour, ax=ax[0], orientation="horizontal", fraction=0.04, aspect=30, pad=0.1)
cbar0.set_label(
    r'$ \log \Sigma_{\rm gas}$',
    fontsize=12
)


# ============ Dust v_r ============
r_d = particles[:,1]
phi_d = particles[:,2]
x_d = -r_d*np.cos(phi_d)
y_d = -r_d*np.sin(phi_d)
ax[1].set_facecolor("k")
vrs = ax[1].scatter(x_d,y_d,c=particles[:,3], alpha=0.5, cmap="coolwarm", vmin=-0.03, vmax=0.03)
ax[1].set_title("Dust $v_{r}$")

cbar1 = fig.colorbar(vrs, ax=ax[1], orientation="horizontal", fraction=0.04, aspect=30, pad=0.1)
cbar1.set_label(
    r'$v_{r}$',
    fontsize=12
)

# =========== Dust v_phi ============
ax[2].set_facecolor("k")
vphis = ax[2].scatter(x_d,y_d,c=particles[:,4], alpha=0.5, cmap="coolwarm")
ax[2].set_title("Dust $v_{\phi}$")

cbar2 = fig.colorbar(vrs, ax=ax[2], orientation="horizontal", fraction=0.04, aspect=30, pad=0.1)
cbar2.set_label(
    r'$v_{\phi}$',
    fontsize=12
)

fig.savefig(f"../figures/{sim}/output_{o}.png", dpi=300)

fig_conv,ax_conv = plt.subplots(figsize=(7,5))

outputs = np.arange(0,o,1)
timesteps = (dt/np.pi)*ninterm*outputs
planet_r = 1

gap_depths = np.zeros(len(outputs))

for o in outputs:
    sigma_gas = np.fromfile(f"{wd+sim}/gasdens{o}.dat").reshape(nrad,nphi)  
    sigma_gas_1D = np.mean(sigma_gas, axis=1)
    planet_i = min(range(len(r)), key=lambda i: abs(r[i]-planet_r))
    sigma_planet_r = sigma_gas_1D[planet_i]
    gap_depths[o] = sigma_planet_r


ax_conv.plot(timesteps, gap_depths)
ax_conv.set_xlabel("Time (yrs)")
ax_conv.set_ylabel("Gas surface density at r=1")
ax_conv.set_xlim(0,980)

fig_conv.savefig(f"../figures/{sim}/Gas_depth_evo.png", dpi=300)