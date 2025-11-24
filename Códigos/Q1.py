import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Dados do enunciado
# ---------------------------
t = np.array([0.00,0.50,1.00,1.50,2.00,2.50,3.00,3.50,4.00,4.50,5.00,
              5.50,6.00,6.50,7.00,7.50,8.00,8.50,9.00,9.50,10.00], dtype=float)

x1 = np.array([2.0000,1.8377,1.5080,1.0408,0.3228,-0.8418,-1.8678,-2.0077,-1.7759,-1.4131,-0.8997,
               -0.0883,1.1594,1.9594,1.9382,1.6603,1.2561,0.6639,-0.3052,-1.5577,-2.0068], dtype=float)

x2 = np.array([0.0000,-0.5346,-0.7804,-1.1247,-1.8337,-2.6765,-1.0843,0.2562,0.6106,0.8494,1.2514,
               2.0850,2.5563,0.5355,-0.3999,-0.6822,-0.9552,-1.4788,-2.4492,-1.9799,-0.0507], dtype=float)


# ---------------------------
# Mínimos quadrados via equações normais
# ---------------------------
def ls_poly_coeffs(t, y, deg):
    """
    Retorna coeficientes c0..c_deg do polinômio
    P(t)=c0 + c1 t + ... + c_deg t^deg
    usando mínimos quadrados (equações normais).
    """
    # Monta A manualmente (sem np.vander / polyfit)
    A = np.zeros((len(t), deg+1))
    for k in range(deg+1):
        A[:, k] = t**k

    ATA = A.T @ A
    ATy = A.T @ y
    c = np.linalg.solve(ATA, ATy)  # resolver sistema linear é permitido
    return c


def poly_eval(c, t):
    """Avalia polinômio por Horner."""
    res = np.zeros_like(t, dtype=float)
    for coef in reversed(c):
        res = res * t + coef
    return res


degrees = [3, 5, 15]

# Ajustes
coefs_x1 = {d: ls_poly_coeffs(t, x1, d) for d in degrees}
coefs_x2 = {d: ls_poly_coeffs(t, x2, d) for d in degrees}

# EQM
eqm_x1 = {d: np.mean((x1 - poly_eval(coefs_x1[d], t))**2) for d in degrees}
eqm_x2 = {d: np.mean((x2 - poly_eval(coefs_x2[d], t))**2) for d in degrees}

print("EQM x1:", eqm_x1)
print("EQM x2:", eqm_x2)

# ---------------------------
# Gráficos
# ---------------------------
tt = np.linspace(t.min(), t.max(), 500)

plt.figure()
plt.scatter(t, x1, label="dados x1")
for d in degrees:
    plt.plot(tt, poly_eval(coefs_x1[d], tt), label=f"P{d}(t)")
plt.xlabel("t (ms)")
plt.ylabel("x1(t) [V]")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.scatter(t, x2, label="dados x2")
for d in degrees:
    plt.plot(tt, poly_eval(coefs_x2[d], tt), label=f"P{d}(t)")
plt.xlabel("t (ms)")
plt.ylabel("x2(t) [V/ms]")
plt.legend()
plt.grid(True)
plt.show()
