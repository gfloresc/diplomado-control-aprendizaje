# Diplomado en Control y Aprendizaje, TecNM campus Chihuahua - TAMIU
# Sesión 1, Laboratorio 1: el modelo y el simulador (código de las láminas)
# Dr. Gerardo Flores, Dr. Abraham E. Rodríguez Mata

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

m, l, b, g = 0.5, 0.3, 0.05, 9.81

def f(t, x, u):
    # estado x = [theta, theta_punto]
    th, om = x

    # dx/dt, un renglón por estado
    dth = om                    # = x2
    dom = ((-g/l)*np.sin(th)
           - (b/(m*l**2))*om
           + u/(m*l**2))

    return [dth, dom]           # = dx/dt

def u_cero(t, x): return 0.0

def u_pd(t, x, kp=5.0, kd=1.0):
    return -kp*x[0] - kd*x[1]

ctrl = u_cero   # una FUNCIÓN; cámbiala por u_pd
# otras ganancias:
# ctrl = lambda t, x: u_pd(t, x, kp=1.0)
sol = solve_ivp(
    lambda t, x: f(t, x, ctrl(t, x)),
    [0, 5], [0.1, 0.0], max_step=0.01)
plt.plot(sol.t, sol.y[0])
plt.xlabel('Tiempo [s]'); plt.ylabel(r'$\theta$ [rad]')
plt.show()
