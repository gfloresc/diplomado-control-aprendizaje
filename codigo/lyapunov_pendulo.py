# lyapunov_pendulo.py: Sesión 3, energía y funciones de Lyapunov
# Descarga: github.com/gfloresc/diplomado-control-aprendizaje, carpeta codigo/
# Diplomado en Control y Aprendizaje, TecNM campus Chihuahua - TAMIU
#
# El mismo péndulo de las Sesiones 1 y 2 (m = 0.5 kg, l = 0.3 m, b = 0.05).
# Elige un ejemplo de clase abajo, córrelo, y mira el péndulo junto con
# su energía (o función de Lyapunov) V(t).
#
# MARCAS. Cada lámina de la Sesión 3 tiene un recuadro gris con una marca.
# Búscala en este archivo para encontrar sus líneas:
#   [ENERGIA] la energía del péndulo y su razón de cambio
#   [PDG]    Diseño 1: PD + compensación de gravedad, a partir de una V
#   [BOMBEO]  Diseño 2: bombeo de energía con un motor débil
#   [ATRAPAR]  cambio al controlador de equilibrio cerca de arriba

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ===================== EJEMPLOS DE CLASE =====================
ESCENARIOS = {
    # --- [ENERGIA] el péndulo libre (sin motor) ---
    'libre':          dict(ley='ninguna', theta0=2.5),          # E baja
    'libre_sin_friccion':  dict(ley='ninguna', theta0=2.5, b=0.0),   # E constante
    'libre_arriba':      dict(ley='ninguna', theta0=np.pi),        # ¿se queda arriba?

    # --- [PDG] Diseño 1: sostener cualquier ángulo ---
    'sostener_lado':     dict(ley='pdg', objetivo=np.pi/2),       # horizontal
    'sostener_120':      dict(ley='pdg', objetivo=2*np.pi/3),     # 120 grados
    'sostener_arriba':      dict(ley='pdg', objetivo=np.pi),         # arriba
    'sostener_m_errada':  dict(ley='pdg', objetivo=np.pi/2, m=0.6),  # error constante

    # --- [BOMBEO] Diseño 2: subir con un motor de 1.2 N.m ---
    'bombeo':      dict(ley='bombeo'),                      # bombear, atrapar
    'bombeo_sin_atrapar': dict(ley='bombeo', atrapar=False),        # se acerca arriba muy lento
    'bombeo_suave':    dict(ley='bombeo', k=2.0),               # bombeo suave
    'bombeo_debil':  dict(ley='bombeo', umax=0.6),            # 0.6 N.m
    'bombeo_en_reposo': dict(ley='bombeo', theta0=0.0),          # nunca arranca
    'bombeo_muy_debil': dict(ley='bombeo', umax=0.35),          # nunca llega

    # --- Laboratorio 3: agrega tus escenarios aquí, uno por línea ---
    'mi_prueba':       dict(ley='pdg', objetivo=np.pi/4),
}

ESCENARIO = 'bombeo'     # <- cambia este nombre

_s = ESCENARIOS[ESCENARIO]
LEY = _s.get('ley', 'bombeo')        # 'ninguna', 'pdg' o 'bombeo'
M_REAL = _s.get('m', 0.5)           # masa real [kg]
M_MODELO = 0.5                       # masa que cree el controlador [kg]
B = _s.get('b', 0.05)               # fricción
OBJETIVO = _s.get('objetivo', np.pi)    # 'pdg': ángulo a sostener [rad]
KP, KD = _s.get('kp', 16.0), _s.get('kd', 8.0)   # ganancias de 'pdg' y del atrapado
K_BOMBEO = _s.get('k', 20.0)          # 'bombeo': ganancia de bombeo
U_MAX = _s.get('umax', 1.2)         # límite del motor [N.m] (¡menor que mgl!)
ATRAPAR = _s.get('atrapar', True)       # 'bombeo': equilibrar cerca de arriba
THETA0 = _s.get('theta0', 0.05)     # ángulo inicial [rad], en reposo

G, L = 9.81, 0.3
T_FIN, H, FPS = 15.0, 0.001, 30


# ---------------- [ENERGIA] el péndulo y su energía ----------------
def planta(x, u):
    """m l^2 theta'' = -m g l sin(theta) - b theta' + u."""
    th, om = x
    return np.array([om, (-M_REAL*G*L*np.sin(th) - B*om + u)
                     / (M_REAL*L**2)])


def energia(th, om, m=M_MODELO):
    """E = cinética + potencial; cero colgando en reposo, 2 m g l arriba."""
    return 0.5*m*L**2*om**2 + m*G*L*(1 - np.cos(th))


E_TOP = 2*M_MODELO*G*L               # energía del péndulo arriba


def wrap(a):
    """Ángulo en [-pi, pi)."""
    return (a + np.pi) % (2*np.pi) - np.pi


# ---------------- los controladores ----------------
def pd_gravedad(th, om, objetivo):
    """[PDG] u = m g l sin(theta) - m l^2 (kp e + kd e'), e = theta - objetivo."""
    e = wrap(th - objetivo)
    return M_MODELO*G*L*np.sin(th) - M_MODELO*L**2*(KP*e + KD*om)


def control(th, om, mem):
    if LEY == 'ninguna':
        return 0.0
    if LEY == 'pdg':
        return float(np.clip(pd_gravedad(th, om, OBJETIVO), -3.0, 3.0))
    # [ATRAPAR] después del cambio (se decide en simular), equilibrar arriba
    if mem['atrapado']:
        return float(np.clip(pd_gravedad(th, om, np.pi), -U_MAX, U_MAX))
    # [BOMBEO] bombear energía: u = (b - k (E - E_top)) theta', y saturar
    e_tilde = energia(th, om) - E_TOP
    return float(np.clip((B - K_BOMBEO*e_tilde)*om, -U_MAX, U_MAX))


def lyapunov(th, om):
    """La función V(t) que se grafica para cada ley."""
    if LEY == 'pdg':                   # V = 1/2 m l^2 (e'^2 + kp e^2)
        e = wrap(th - OBJETIVO)
        return 0.5*M_MODELO*L**2*(om**2 + KP*e**2)
    if LEY == 'bombeo':                 # V = 1/2 (E - E_top)^2
        return 0.5*(energia(th, om) - E_TOP)**2
    return energia(th, om, M_REAL)      # péndulo libre: V = E


def simular():
    x = np.array([THETA0, 0.0]); mem = {'atrapado': False, 't_atrapado': None}
    keep = round(1/(FPS*H)); out = []
    for k in range(int(T_FIN/H) + 1):
        t = k*H
        # [ATRAPAR] cambiar una vez, entre pasos: cerca de arriba Y lento
        cerca = abs(wrap(x[0] - np.pi)) < 0.3 and abs(x[1]) < 3.0
        if LEY == 'bombeo' and ATRAPAR and cerca and not mem['atrapado']:
            mem['atrapado'], mem['t_atrapado'] = True, t   # tiempo de cambio con resolución H
        u = control(x[0], x[1], mem)
        if k % keep == 0:
            out.append([t, x[0], u, lyapunov(*x)])
        f = lambda z: planta(z, control(z[0], z[1], mem))  # modo fijo
        k1 = f(x); k2 = f(x + H/2*k1); k3 = f(x + H/2*k2); k4 = f(x + H*k3)
        x = x + H/6*(k1 + 2*k2 + 2*k3 + k4)
    return mem['t_atrapado'], np.array(out).T


# ---------------- animación ----------------
def animate(t, th, u, V):
    fig = plt.figure(figsize=(10, 4.5))
    ax0 = fig.add_subplot(1, 2, 1)
    ax1 = fig.add_subplot(3, 2, 2); ax2 = fig.add_subplot(3, 2, 4)
    ax3 = fig.add_subplot(3, 2, 6)
    ax0.set_xlim(-0.4, 0.4); ax0.set_ylim(-0.4, 0.4)
    ax0.set_aspect('equal'); ax0.axis('off'); ax0.set_title(ESCENARIO)
    ax0.plot(0, 0, 'ks', ms=6)
    rod, = ax0.plot([], [], lw=3, color='#1F6F8B')
    bob, = ax0.plot([], [], 'o', ms=14, color='#1F6F8B')
    label = ax0.text(-0.38, -0.36, '')
    vname = 'E [J]' if LEY == 'ninguna' else 'V'
    curves = []
    for ax, y, lab, c in [(ax1, th, r'$\theta$ [rad]', '#1F6F8B'),
                          (ax2, V, vname, '#4C956C'),
                          (ax3, u, 'u [N.m]', '#C1666B')]:
        ax.set_xlim(0, T_FIN); pad = 0.1*(y.max() - y.min()) + 0.05
        ax.set_ylim(y.min() - pad, y.max() + pad); ax.set_ylabel(lab)
        curves.append(ax.plot([], [], color=c, lw=1.5)[0])
    ax3.set_xlabel('Tiempo [s]'); fig.tight_layout()

    def update(k):
        x, y = L*np.sin(th[k]), -L*np.cos(th[k])
        rod.set_data([0, x], [0, y]); bob.set_data([x], [y])
        for c, y_ in zip(curves, (th, V, u)):
            c.set_data(t[:k+1], y_[:k+1])
        label.set_text(f't = {t[k]:.1f} s')
        return [rod, bob, label] + curves

    return FuncAnimation(fig, update, frames=len(t),
                         interval=1000/FPS, blit=True)


def save_summary(t, th, u, V):
    """Guarda ángulo, V y par en <ESCENARIO>.png, para la tarea."""
    fig, axs = plt.subplots(3, 1, figsize=(6, 5), sharex=True)
    for ax, y, lab, c in [(axs[0], th, r'$\theta$ [rad]', '#1F6F8B'),
                          (axs[1], V, 'V', '#4C956C'),
                          (axs[2], u, 'u [N.m]', '#C1666B')]:
        ax.plot(t, y, color=c); ax.set_ylabel(lab); ax.grid(alpha=0.3)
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
    t_catch, (t, th, u, V) = simular()
    dV = np.diff(V)
    print(f'{ESCENARIO}: ángulo final {th[-1]:.3f} rad, V final {V[-1]:.2e},'
          f' mayor aumento de V en un cuadro {max(dV.max(), 0):.2e},'
          f' |u| máx {np.abs(u).max():.2f} N.m')
    if LEY == 'bombeo':
        print('  atrapado en t =', 'nunca' if t_catch is None
              else f'{t_catch:.2f} s')
    save_summary(t, th, u, V)            # escribe <ESCENARIO>.png
    show(animate(t, th, u, V))
