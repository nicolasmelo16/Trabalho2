import numpy as np
import matplotlib.pyplot as plt

L_final = 1.5  # km
ref = 0.7782378  # referência para Y(1.5)

def integrand(s):
    return np.sin(s**2)

def rect_rule(L, N):
    h = L / N
    s = np.linspace(0, L-h, N)  # esquerda
    return h * np.sum(integrand(s))

def trap_rule(L, N):
    h = L / N
    s = np.linspace(0, L, N+1)
    f = integrand(s)
    return h*(0.5*f[0] + np.sum(f[1:-1]) + 0.5*f[-1])

def simpson_rule(L, N):
    if N % 2 != 0:
        raise ValueError("Simpson requer N par")
    h = L / N
    s = np.linspace(0, L, N+1)
    f = integrand(s)
    odd = np.sum(f[1:-1:2])
    even = np.sum(f[2:-1:2])
    return (h/3.0)*(f[0] + f[-1] + 4*odd + 2*even)

# ---------------------------
# Tabela de aproximações
# ---------------------------
methods = {
    "Retângulos (esq.)": rect_rule,
    "Trapézios": trap_rule,
    "Simpson": simpson_rule
}

print("Comparação em L=1.5 km\n")
for N in [10, 100]:
    print(f"N = {N}")
    for name, fn in methods.items():
        val = fn(L_final, N)
        err = abs(val - ref)
        print(f"  {name:18s}  Y={val:.6f} km   erro={err:.6e} km")
    print()

# ---------------------------
# Gráfico Y(L) em [0, 1.5]
# (Simpson N=100)
# ---------------------------
L_vals = np.linspace(0, L_final, 200)
Y_vals = np.array([simpson_rule(Li, 100) for Li in L_vals])

plt.figure()
plt.plot(L_vals, Y_vals, label="Simpson N=100")
plt.xlabel("L [km]")
plt.ylabel("Y(L) [km]")
plt.title("Y(L) = ∫0^L sin(s²) ds")
plt.grid(True)
plt.legend()
plt.tight_layout()

# salva na pasta atual
plt.savefig("Q4_Y_vs_L_Simpson_N100.png", dpi=300)

plt.show()
