"""
modelo_pendulo.py: Sesión 1, Laboratorio 1
Péndulo simple (no lineal): simulación y animación
Diplomado en Control y Aprendizaje, TecNM campus Chihuahua - TAMIU
Descarga: github.com/gfloresc/diplomado-control-aprendizaje, carpeta codigo/

   x1 = theta, x2 = theta_punto, u = tau

   x1' = x2
   x2' = -(g/l) sin(x1) - b/(m*l^2) x2 + 1/(m*l^2) u

En clase: córrelo, luego cambia el controlador en control() y mira cómo la
respuesta sigue (o no sigue) a la referencia.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---------------- 1. Parámetros físicos ----------------
m = 0.5      # masa [kg]
l = 0.3      # longitud de la varilla [m]
b = 0.05     # fricción viscosa en la articulación [N*m*s]
g = 9.81     # gravedad [m/s^2]

J = m * l**2  # inercia equivalente, aparece en todos los términos

# ---------------- 2. Referencia deseada ----------------
# Ángulo deseado constante [rad]. theta = 0 es colgando hacia abajo.
theta_d = np.pi / 4       # 45 grados

def reference(t):
    """Ángulo deseado. Regresa una constante, o descomenta una que cambie en el tiempo."""
    return theta_d
    # return 0.5 * np.sin(0.8 * t)                  # seguimiento senoidal
    # return theta_d if t > 2.0 else 0.0            # escalón retrasado

# ---------------- 3. Ley de control ----------------
# Ganancias que usan las opciones de abajo
kp, kd = 2.0, 0.2

def control(t, x):
    """
    Par de entrada u = tau.
    Solo UNA opción debe estar activa; las demás se quedan comentadas.
    """
    theta, theta_dot = x
    e = reference(t) - theta        # error de posición
    e_dot = -theta_dot              # derivada del error (referencia constante)

    # --- Opción 0 (por omisión): sin control, respuesta libre ---
    return 0.0

    # --- Opción 1: control PD ---
    # return kp * e + kd * e_dot

    # --- Opción 2: PD + compensación de gravedad ---
    # return m * g * l * np.sin(theta) + kp * e + kd * e_dot

    # --- Opción 3: linealización por retroalimentación (par calculado, Sesión 2) ---
    # v = kp * e + kd * e_dot                       # entrada lineal virtual
    # return m * g * l * np.sin(theta) + b * theta_dot + J * v

    # --- Opción 4: par constante, para ver el equilibrio desplazado ---
    # return 0.3

# ---------------- 4. Dinámica y simulación (Runge-Kutta 4) ----------------
def f(t, x):
    """Campo vectorial del péndulo."""
    x1, x2 = x
    u = control(t, x)
    dx1 = x2
    dx2 = -(g / l) * np.sin(x1) - (b / J) * x2 + (1.0 / J) * u
    return np.array([dx1, dx2])

dt = 0.01                   # paso de integración [s]
T = 10.0                    # tiempo total de simulación [s]
t = np.arange(0.0, T, dt)   # vector de tiempo

x = np.zeros((len(t), 2))   # historia del estado [theta, theta_punto]
x[0] = [np.pi / 3, 0.0]     # condición inicial: 60 grados, en reposo

u_hist = np.zeros(len(t))   # historia del par, para la gráfica

for i in range(len(t) - 1):
    u_hist[i] = control(t[i], x[i])
    # las cuatro pendientes de RK4
    k1 = f(t[i],        x[i])
    k2 = f(t[i] + dt/2, x[i] + dt/2 * k1)
    k3 = f(t[i] + dt/2, x[i] + dt/2 * k2)
    k4 = f(t[i] + dt,   x[i] + dt * k3)
    x[i+1] = x[i] + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

u_hist[-1] = control(t[-1], x[-1])

theta = x[:, 0]                            # ángulo
ref = np.array([reference(ti) for ti in t])  # referencia en el tiempo

# ---------------- 5. Figura: animación (izquierda) + gráficas (derecha) ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

# --- Panel izquierdo: el péndulo ---
L_view = 0.5   # escala fija de la vista [m], independiente de l

ax1.set_xlim(-1.5*L_view, 1.5*L_view)
ax1.set_ylim(-1.5*L_view, 1.0*L_view)
ax1.set_aspect('equal')
ax1.axis('off')
ax1.set_title('Péndulo simple')

# pivote en el origen
ax1.plot(0, 0, 'ko', ms=8)

# línea punteada con el ángulo deseado
ax1.plot([0, l*np.sin(theta_d)], [0, -l*np.cos(theta_d)],
         '--', color='0.6', lw=1.5, label='referencia')
ax1.legend(loc='upper right', fontsize=8)

rod, = ax1.plot([], [], color='teal', lw=3)              # varilla
bob, = ax1.plot([], [], 'o', color='darkred', ms=16)     # masa en la punta
clock = ax1.text(-1.4*l, 0.85*l, '', fontsize=9)         # reloj

# --- Panel derecho: ángulo y par ---
ax2.set_xlim(0, T)
ax2.set_xlabel('t [s]')
ax2.set_ylabel('theta [rad]')
ax2.set_title('Ángulo y par de control')
ax2.grid(alpha=0.3)
ax2.plot(t, ref, '--', color='0.6', lw=1.5)   # referencia
ax2.plot(t, theta, color='0.85', lw=1)        # respuesta completa, de fondo
trace, = ax2.plot([], [], color='darkred', lw=2)   # trazo que crece
marker, = ax2.plot([], [], 'o', color='darkred')   # marcador del tiempo actual

ax3 = ax2.twinx()                              # segundo eje y para el par
ax3.set_ylabel('u [N*m]', color='#4C956C')
ax3.tick_params(axis='y', labelcolor='#4C956C')
torque, = ax3.plot([], [], color='#4C956C', lw=1.5, alpha=0.8)
ax3.set_ylim(min(u_hist) - 0.1, max(u_hist) + 0.1)

# ---------------- 6. Función de animación ----------------
skip = 3   # dibuja 1 de cada 3 muestras para que corra fluido

def update(i):
    j = i * skip
    # posición de la punta (theta = 0 apunta hacia abajo)
    xt = l * np.sin(theta[j])
    yt = -l * np.cos(theta[j])

    rod.set_data([0, xt], [0, yt])       # mueve la varilla
    bob.set_data([xt], [yt])             # mueve la masa
    clock.set_text(f't = {t[j]:.1f} s')

    trace.set_data(t[:j], theta[:j])     # trazo que crece
    marker.set_data([t[j]], [theta[j]])
    torque.set_data(t[:j], u_hist[:j])   # par aplicado
    return rod, bob, trace, marker, torque, clock

ani = FuncAnimation(fig, update, frames=len(t)//skip,
                    interval=20, blit=False, repeat=True)

plt.tight_layout()
plt.show()

# Para guardarla como GIF (requiere pillow), descomenta:
# ani.save('pendulum.gif', writer='pillow', fps=30)
