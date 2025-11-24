import numpy as np
import matplotlib.pyplot as plt

mu = 1.0

def f(x):
    x1, x2 = x
    dx1 = x2
    dx2 = mu*(1 - x1**2)*x2 - x1
    return np.array([dx1, dx2], dtype=float)

def euler_system(x0, t0, tf, h):
    N = int(round((tf - t0)/h))
    t = np.linspace(t0, tf, N+1)
    x = np.zeros((N+1, len(x0)))
    x[0]=x0
    for k in range(N):
        x[k+1] = x[k] + h*f(x[k])
    return t, x

def rk4_system(x0, t0, tf, h):
    N = int(round((tf - t0)/h))
    t = np.linspace(t0, tf, N+1)
    x = np.zeros((N+1, len(x0)))
    x[0]=x0
    for k in range(N):
        k1 = f(x[k])
        k2 = f(x[k] + 0.5*h*k1)
        k3 = f(x[k] + 0.5*h*k2)
        k4 = f(x[k] + h*k3)
        x[k+1] = x[k] + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    return t, x

x0 = np.array([2.0, 0.0])
t0, tf = 0.0, 20.0

hs = [0.2, 0.05]

for h in hs:
    t_e, x_e = euler_system(x0, t0, tf, h)
    t_r, x_r = rk4_system(x0, t0, tf, h)

    # x1 vs t
    plt.figure()
    plt.plot(t_e, x_e[:,0], label=f"Euler h={h} ms")
    plt.plot(t_r, x_r[:,0], label=f"RK4 h={h} ms")
    plt.xlabel("t (ms)")
    plt.ylabel("x1(t) [V]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"Q3_x1_vs_t_h_{h}.png", dpi=300)
    plt.show()

    # x2 vs t
    plt.figure()
    plt.plot(t_e, x_e[:,1], label=f"Euler h={h} ms")
    plt.plot(t_r, x_r[:,1], label=f"RK4 h={h} ms")
    plt.xlabel("t (ms)")
    plt.ylabel("x2(t) [V/ms]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"Q3_x2_vs_t_h_{h}.png", dpi=300)
    plt.show()

    # Retrato de fase
    plt.figure()
    plt.plot(x_e[:,0], x_e[:,1], label=f"Euler h={h} ms")
    plt.plot(x_r[:,0], x_r[:,1], label=f"RK4 h={h} ms")
    plt.xlabel("x1(t) [V]")
    plt.ylabel("x2(t) [V/ms]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"Q3_fase_h_{h}.png", dpi=300)
    plt.show()
