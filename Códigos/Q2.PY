import numpy as np
import matplotlib.pyplot as plt

# Lucro e derivadas
def L(x):   return -300*x**3 + 8170.4*x**2 - 53112*x + 111800
def Lp(x):  return -900*x**2 + 16340.8*x - 53112
def Lpp(x): return -1800*x + 16340.8

# ---------------------------
# Newton sem backtracking
# ---------------------------
def newton_no_bt(q0, eps=1e-5, maxit=50):
    q = q0
    iters = [q]
    for _ in range(maxit):
        fp  = Lp(q)
        fpp = Lpp(q)
        if abs(fp) < eps:
            break
        q_new = q - fp/fpp
        iters.append(q_new)
        if abs(q_new - q) < eps:
            q = q_new
            break
        q = q_new
    return q, np.array(iters)

# ---------------------------
# Newton com backtracking (não convexo)
# Minimiza f = -L
# ---------------------------
def newton_bt(q0, eps=1e-5, alpha=0.5, c=1e-4, maxit=100):
    f = lambda x: -L(x)
    g = lambda x: -Lp(x)   # gradiente de f
    h = lambda x: -Lpp(x)  # hessiano de f

    q = q0
    iters = [q]

    for _ in range(maxit):
        grad = g(q)
        if abs(grad) < eps:
            break
        hess = h(q)

        # Direção de busca
        if hess > 0:
            p = -grad/hess        # Newton
        else:
            p = -grad             # descida íngreme

        # Backtracking Armijo + domínio [0,20]
        t = 1.0
        while True:
            q_new = q + t*p
            if q_new < 0 or q_new > 20:
                t *= alpha
            elif f(q_new) <= f(q) + c*t*grad*p:
                break
            else:
                t *= alpha
            if t < 1e-12:
                break

        iters.append(q_new)

        if abs(q_new - q) < eps:
            q = q_new
            break
        q = q_new

    return q, np.array(iters)

# Rodar casos
degrees = [6, 11]
cases = []
for q0 in degrees:
    q_star, it_no = newton_no_bt(q0)
    cases.append(("Newton s/ BT", q0, q_star, it_no))
    q_star_bt, it_bt = newton_bt(q0, alpha=0.5)
    cases.append(("Newton c/ BT", q0, q_star_bt, it_bt))

# Plot L(q) + iterações
qq = np.linspace(0, 20, 500)
plt.figure()
plt.plot(qq, L(qq), label="L(q)")

markers = {
    ("Newton s/ BT",6):"o",
    ("Newton s/ BT",11):"s",
    ("Newton c/ BT",6):"^",
    ("Newton c/ BT",11):"d",
}

for method, q0, q_star, iters in cases:
    plt.scatter(iters, L(iters),
                marker=markers[(method,q0)],
                label=f"{method}, q0={q0}")

plt.xlabel("qinj (MMPCD)")
plt.ylabel("L(qinj) [USD/dia]")
plt.grid(True)
plt.legend()
plt.show()

# Impressão final
for method, q0, q_star, iters in cases:
    print(method, "q0=",q0,"-> q*=",q_star," L(q*)=",L(q_star),
          " iter=",len(iters)-1)
