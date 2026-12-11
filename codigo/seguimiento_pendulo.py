# seguimiento_pendulo.py: Sesión 2, seguimiento con el péndulo actuado
# Descarga: github.com/gfloresc/diplomado-control-aprendizaje, carpeta codigo/
# Diplomado en Control y Aprendizaje, TecNM campus Chihuahua - TAMIU
#
# El mismo péndulo de la Sesión 1 (m = 0.5 kg, l = 0.3 m, b = 0.05, par del
# motor u en el pivote). Ahora la meta es SEGUIR un camino theta_d(t), no solo
# sostener un punto. Elige un ejemplo de clase abajo.
#
# MARCAS. Las láminas tienen recuadros grises con una marca. Búscala aquí:
#   [PATH]   el camino deseado theta_d(t) y sus derivadas
#   [ERR]    el error de seguimiento e = theta - theta_d
#   [CT]     el controlador de par calculado (cancelar, luego PD)
#   [PD]     PD sobre el error con prealimentación de aceleración, para comparar
#   [MODEL]  el modelo que cree el controlador (puede estar mal)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ===================== EJEMPLOS DE CLASE =====================
ESCENARIOS = {
    # --- [PATH] regulación contra seguimiento ---
    'hold_top':      dict(path='hold', target=np.pi),   # regulación
    'hold_side':     dict(path='hold', target=np.pi/2), # sostener horizontal
    'sine':          dict(path='sine'),                 # oscilar alrededor de abajo

    # --- Ejercicio 1: el balanceo más barato (A = 0.2 rad) ---
    # start='path': el péndulo empieza SOBRE el camino, así que el par que se
    # imprime es el par del propio camino, sin transitorio de arranque
    'swing_slow':    dict(path='sine', amp=0.2, freq=2.0, start='path'),
    'swing_natural': dict(path='sine', amp=0.2, freq=5.72, start='path'),
    'swing_fast10':  dict(path='sine', amp=0.2, freq=10.0, start='path'),
    'swing_top':     dict(path='sine', amp=0.2, freq=5.72, center=np.pi,
                          start='path'),

    # --- girar a velocidad constante, con o sin compensar la fricción ---
    'spin':          dict(path='spin'),                 # el error va a 0
    'spin_no_fc':    dict(path='spin', fc=False),       # atraso constante

    # --- [CT] contra [PD] en un camino de subida ---
    'swing_up':      dict(path='swing'),                # par calculado
    'swing_up_pd':   dict(path='swing', law='pd'),      # solo PD: se atora
    'swing_up_pd_high': dict(path='swing', law='pd', kp=64.0, kd=16.0),  # sube,
                                                        # con mucho error en el camino

    # --- modelo equivocado: la cancelación es imperfecta ---
    'heavy':         dict(path='hold', target=np.pi/2, m=0.6),  # error constante
    'heavy_high_k':  dict(path='hold', target=np.pi/2, m=0.6, kp=64.0, kd=16.0),
    'heavy_integral': dict(path='hold', target=np.pi/2, m=0.6, ki=20.0),
    'heavy_swing':   dict(path='swing', m=0.6),         # sigue con error

    # --- límite del motor ---
    'swing_limited': dict(path='swing', umax=1.2),      # se satura, falla
    'swing_fast':    dict(path='swing', T=1.0),         # pide más par

    # --- Ejercicio 2: una recta en lugar del medio coseno ---
    'ramp_up':       dict(path='ramp'),                 # se atrasa y se pasa

    # --- agrega tus propios escenarios aquí abajo ---
    'mi_prueba':     dict(path='swing', T=2.0, m=0.55),
}

ESCENARIO = 'swing_up'     # <- cambia este nombre

_s = ESCENARIOS[ESCENARIO]
PATH = _s.get('path', 'swing')      # 'hold', 'sine', 'swing', 'ramp' o 'spin'
TARGET = _s.get('target', np.pi)    # ángulo a sostener, para 'hold'
T_PATH = _s.get('T', 3.0)           # duración de la subida [s]
LAW = _s.get('law', 'ct')           # 'ct' par calculado, 'pd' PD + prealimentación
FRIC_COMP = _s.get('fc', True)      # ¿cancelar la fricción en 'ct'?
AMP = _s.get('amp', 0.8)            # 'sine': amplitud [rad]
FREQ = _s.get('freq', 2.0)          # 'sine': frecuencia [rad/s]
CENTER = _s.get('center', 0.0)      # 'sine': ángulo central [rad]
OMEGA = _s.get('omega', 2.0)        # 'spin': velocidad constante [rad/s]
M_REAL = _s.get('m', 0.5)           # masa real [kg]
KP = _s.get('kp', 16.0)             # dinámica del error: e'' + KD e' + KP e = 0
KD = _s.get('kd', 8.0)
KI = _s.get('ki', 0.0)              # ganancia integral sobre e
U_MAX = _s.get('umax', 3.0)         # límite del motor [N.m]
START = _s.get('start', 'rest')     # 'rest': colgando en reposo; 'path': sobre el camino

# ---------------- datos fijos ----------------
L, G, B = 0.3, 9.81, 0.05
M_MODEL = 0.5                       # [MODEL] la masa que cree el controlador
T_END, H, FPS = 6.0, 0.001, 30


# ---------------- [PATH] el camino deseado ----------------
def path(t):
    """Regresa theta_d, theta_d', theta_d'' en el tiempo t."""
    if PATH == 'hold':
        return TARGET, 0.0, 0.0
    if PATH == 'sine':                      # CENTER + AMP sin(FREQ t)
        a, w = AMP, FREQ
        return (CENTER + a*np.sin(w*t), a*w*np.cos(w*t),
                -a*w**2*np.sin(w*t))
    if PATH == 'spin':                      # girar para siempre a velocidad OMEGA
        return OMEGA*t, OMEGA, 0.0
    if PATH == 'ramp':                      # recta de 0 a pi en T
        if t >= T_PATH:
            return np.pi, 0.0, 0.0
        return np.pi*t/T_PATH, np.pi/T_PATH, 0.0
    # 'swing': subida suave de 0 a pi en T_PATH segundos, y luego sostener
    if t >= T_PATH:
        return np.pi, 0.0, 0.0
    w = np.pi/T_PATH
    return (np.pi/2*(1 - np.cos(w*t)),
            np.pi/2*w*np.sin(w*t),
            np.pi/2*w**2*np.cos(w*t))


# ---------------- el péndulo verdadero ----------------
def plant(x, u):
    th, om = x
    dom = (-M_REAL*G*L*np.sin(th) - B*om + u) / (M_REAL*L**2)
    return np.array([om, dom])


# ---------------- los controladores ----------------
def controller(t, x, mem):
    th, om = x
    thd, thd_dot, thd_ddot = path(t)
    e, e_dot = th - thd, om - thd_dot               # [ERR]
    mem['z'] += e*H                                 # integral de e
    v = thd_ddot - KD*e_dot - KP*e - KI*mem['z']    # e'' que queremos
    if LAW == 'pd':                                 # [PD] sin compensar gravedad ni fricción
        return M_MODEL*L**2 * v
    # [CT] par calculado: cancelar gravedad y fricción, luego PD
    friction = B*om if FRIC_COMP else 0.0
    return M_MODEL*L**2 * v + M_MODEL*G*L*np.sin(th) + friction


def simulate():
    if START == 'path':                 # sobre el camino: theta(0), theta'(0)
        x = np.array(path(0.0)[:2], dtype=float)
    else:                               # colgando, en reposo
        x = np.array([0.0, 0.0])
    mem = {'z': 0.0}
    keep = round(1/(FPS*H))
    out = []
    for k in range(int(T_END/H) + 1):
        t = k*H
        u = float(np.clip(controller(t, x, mem), -U_MAX, U_MAX))
        if k % keep == 0:
            out.append([t, x[0], path(t)[0], u])
        k1 = plant(x, u); k2 = plant(x + H/2*k1, u)
        k3 = plant(x + H/2*k2, u); k4 = plant(x + H*k3, u)
        x = x + H/6*(k1 + 2*k2 + 2*k3 + k4)
    return np.array(out).T


# ---------------- animación ----------------
def animate(t, th, thd, u):
    fig = plt.figure(figsize=(10, 4.5))
    ax0 = fig.add_subplot(1, 2, 1)
    ax1 = fig.add_subplot(3, 2, 2); ax2 = fig.add_subplot(3, 2, 4)
    ax3 = fig.add_subplot(3, 2, 6)
    ax0.set_xlim(-0.4, 0.4); ax0.set_ylim(-0.4, 0.4)
    ax0.set_aspect('equal'); ax0.axis('off'); ax0.set_title(ESCENARIO)
    ghost, = ax0.plot([], [], lw=2, ls='--', color='#CCCCCC')   # deseado
    rod, = ax0.plot([], [], lw=3, color='#1F6F8B')
    bob, = ax0.plot([], [], 'o', ms=14, color='#1F6F8B')
    ax0.plot(0, 0, 'ks', ms=6)
    label = ax0.text(-0.38, -0.36, '', fontsize=10)
    e = th - thd
    for ax, y, lab in [(ax1, (thd, th), r'$\theta$ [rad]'),
                       (ax2, (e,), r'$e=\theta-\theta_d$'),
                       (ax3, (u,), 'u [N.m]')]:
        ax.set_xlim(0, T_END); ax.axhline(0, color='k', ls=':', lw=1)
        lo, hi = min(v.min() for v in y), max(v.max() for v in y)
        pad = 0.1*(hi - lo) + 0.05
        ax.set_ylim(lo - pad, hi + pad); ax.set_ylabel(lab)
    ax3.set_xlabel('t [s]')
    c_d, = ax1.plot([], [], ls='--', color='#55606E', label='deseado')
    c_th, = ax1.plot([], [], color='#1F6F8B', label='real')
    ax1.legend(loc='lower right', fontsize=8)
    c_e, = ax2.plot([], [], color='#C1666B')
    c_u, = ax3.plot([], [], color='#4C956C')
    fig.tight_layout()

    def update(k):
        for line, ang in [(rod, th[k]), (ghost, thd[k])]:
            line.set_data([0, L*np.sin(ang)], [0, -L*np.cos(ang)])
        bob.set_data([L*np.sin(th[k])], [-L*np.cos(th[k])])
        c_d.set_data(t[:k+1], thd[:k+1]); c_th.set_data(t[:k+1], th[:k+1])
        c_e.set_data(t[:k+1], e[:k+1]); c_u.set_data(t[:k+1], u[:k+1])
        label.set_text(f't = {t[k]:.1f} s')
        return ghost, rod, bob, c_d, c_th, c_e, c_u, label

    return FuncAnimation(fig, update, frames=len(t),
                         interval=1000/FPS, blit=True)


def save_summary(t, th, thd, u):
    """Guarda ángulo, error y par en <ESCENARIO>.png, para la tarea."""
    fig, axs = plt.subplots(3, 1, figsize=(6, 5), sharex=True)
    axs[0].plot(t, thd, 'k--', lw=1, label='Deseado')
    axs[0].plot(t, th, color='#1F6F8B', label='Real')
    axs[0].legend(loc='best', fontsize=8)
    axs[1].plot(t, th - thd, color='#C1666B')
    axs[2].plot(t, u, color='#4C956C')
    for ax, lab in zip(axs, [r'$\theta$ [rad]', r'$e$ [rad]', r'$u$ [N.m]']):
        ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axs[2].set_xlabel('Tiempo [s]'); axs[0].set_title(ESCENARIO)
    fig.tight_layout(); fig.savefig(f'{ESCENARIO}.png', dpi=150)
    plt.close(fig)


def show(anim):
    """Reproductor en línea en Colab o Jupyter; ventana en otro caso."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
        if get_ipython() is not None:
            plt.close(); display(HTML(anim.to_jshtml())); return
    except ImportError:
        pass
    plt.show()


if __name__ == '__main__':
    t, th, thd, u = simulate()
    e = th - thd
    print(f'{ESCENARIO}: |e| máx {np.abs(e).max():.3f} rad,'
          f' e final {e[-1]:+.4f} rad, |u| máx {np.abs(u).max():.3f} N.m')
    save_summary(t, th, thd, u)          # escribe <ESCENARIO>.png
    show(animate(t, th, thd, u))
