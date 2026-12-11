# rl_pendulo.py: Sesión 4, aprendizaje por refuerzo con el péndulo actuado
# Descarga: github.com/gfloresc/diplomado-control-aprendizaje, carpeta codigo/
# Diplomado en Control y Aprendizaje, TecNM campus Chihuahua - TAMIU
#
# El mismo péndulo de las Sesiones 1 a 3 (m = 0.5 kg, l = 0.3 m, b = 0.05) y el
# mismo motor débil de la Sesión 3 (|u| <= 1.2 N.m, menor que m g l = 1.47).
# Esta vez NO diseñamos el controlador con las ecuaciones: un agente lo aprende
# probando en el simulador, con Q-learning tabular.
#
# MARCAS. Las láminas tienen recuadros grises con una marca. Búscala aquí:
#   [ENTORNO]     el entorno: el péndulo visto como una caja que da estado y recompensa
#   [RECOMPENSA]  la recompensa: lo único que le decimos al agente sobre la meta
#   [ESTADO]   cómo se discretiza el estado (la tabla Q tiene una celda por caja)
#   [QLEARNING]  la regla de actualización de Q-learning
#   [EXPLORAR] exploración epsilon-greedy
#   [ENERGIA]  el bombeo de energía de la Sesión 3, para comparar

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ===================== EJEMPLOS DE CLASE =====================
ESCENARIOS = {
    # --- entrenar y probar desde abajo ---
    'aprender':        dict(),                         # 3000 episodios, unos 30 s
    'pocos_episodios': dict(episodios=300),             # aún no aprende
    'sin_epsilon':     dict(eps_min=0.0, eps_inicio=0.0, inicios='abajo'),  # ¿aprende?
    'sin_epsilon_pesimista': dict(eps_min=0.0, eps_inicio=0.0, inicios='abajo',
                                  q_inicial=-1000.0),     # ahora sí deja de explorar

    # --- [RECOMPENSA] cambiar la recompensa cambia lo que se aprende ---
    'sin_castigo_vel': dict(w_vel=0.0),                # ¿cambia algo?
    'solo_arriba':     dict(recompensa='rala'),         # +1 solo si está arriba

    # --- [ESTADO] la resolución de la tabla ---
    'tabla_gruesa':    dict(n_ang=11, n_vel=11),
    'tabla_fina':      dict(n_ang=51, n_vel=51, episodios=6000),   # unos 60 s

    # --- probar la política aprendida en otro péndulo (sin reentrenar) ---
    'mas_pesado':      dict(m_prueba=0.7),             # entrenado con 0.5 kg
    'motor_debil':     dict(umax_prueba=0.6),          # entrenado con 1.2 N.m

    # --- [ENERGIA] comparar con el controlador de la Sesión 3 ---
    'energia':         dict(ley='energia'),
    'energia_debil':   dict(ley='energia', umax_prueba=0.6),

    # --- agrega tus propios escenarios aquí abajo ---
    'mi_prueba':       dict(episodios=1500, n_ang=21, n_vel=21),
}

ESCENARIO = 'aprender'     # <- cambia este nombre

_s = ESCENARIOS[ESCENARIO]
LEY = _s.get('ley', 'q')               # 'q' política aprendida, 'energia' Sesión 3
EPISODIOS = _s.get('episodios', 3000)  # episodios de entrenamiento
N_ANG = _s.get('n_ang', 31)            # cajas para el ángulo
N_VEL = _s.get('n_vel', 31)            # cajas para la velocidad
ALPHA = _s.get('alpha', 0.2)           # tasa de aprendizaje
GAMMA = _s.get('gamma', 0.99)          # factor de descuento
EPS_INICIO = _s.get('eps_inicio', 1.0) # exploración al principio
EPS_MIN = _s.get('eps_min', 0.05)      # exploración al final
RECOMPENSA = _s.get('recompensa', 'densa')  # 'densa' o 'rala'
W_VEL = _s.get('w_vel', 0.02)          # peso de la velocidad en la recompensa
W_U = _s.get('w_u', 0.01)              # peso del par en la recompensa
M_PRUEBA = _s.get('m_prueba', 0.5)     # masa del péndulo en la prueba
UMAX_PRUEBA = _s.get('umax_prueba', 1.2)  # motor en la prueba
SEMILLA = _s.get('semilla', 0)
INICIOS = _s.get('inicios', 'mixtos')    # 'mixtos' o 'abajo': dónde empiezan los episodios
Q_INICIAL = _s.get('q_inicial', 0.0)     # valor inicial de toda la tabla Q

# ---------------- datos fijos ----------------
L, G, B = 0.3, 9.81, 0.05
M_ENTRENA, UMAX = 0.5, 1.2             # con lo que se entrena
DT, SUB = 0.02, 4                      # el agente decide cada 0.02 s
PASOS_EPISODIO = 250                   # 5 s por episodio
VEL_MAX = 16.0                         # velocidades fuera de +-16 van a la orilla
T_PRUEBA, FPS = 8.0, 30


def wrap(a):
    """Ángulo en [-pi, pi)."""
    return (a + np.pi) % (2*np.pi) - np.pi


# ---------------- [ENTORNO] el entorno ----------------
def paso(x, u, m=M_ENTRENA):
    """Avanza el péndulo DT segundos con par u constante (RK4)."""
    def f(z):
        return np.array([z[1], (-m*G*L*np.sin(z[0]) - B*z[1] + u)/(m*L**2)])
    h = DT/SUB
    for _ in range(SUB):
        k1 = f(x); k2 = f(x + h/2*k1); k3 = f(x + h/2*k2); k4 = f(x + h*k3)
        x = x + h/6*(k1 + 2*k2 + 2*k3 + k4)
    return x


# ---------------- [RECOMPENSA] la recompensa ----------------
def recompensa(x, u):
    e = wrap(x[0] - np.pi)                 # distancia a la posición de arriba
    if RECOMPENSA == 'rala':
        return 1.0 if abs(e) < 0.3 and abs(x[1]) < 2.0 else 0.0
    return -(e**2 + W_VEL*x[1]**2 + W_U*u**2)


# ---------------- [ESTADO] de estado continuo a una celda de la tabla ----------------
ACCIONES = np.array([-UMAX, 0.0, UMAX])   # el agente solo puede elegir entre tres pares


def celda(x):
    i = int((wrap(x[0] - np.pi) + np.pi)/(2*np.pi)*N_ANG) % N_ANG
    j = int(np.clip((x[1] + VEL_MAX)/(2*VEL_MAX)*N_VEL, 0, N_VEL - 1))
    return i, j


# ---------------- [QLEARNING] entrenamiento ----------------
def entrenar():
    rng = np.random.default_rng(SEMILLA)
    Q = np.full((N_ANG, N_VEL, len(ACCIONES)), Q_INICIAL)
    curva = []                              # retorno desde abajo, cada 100 episodios
    for ep in range(EPISODIOS):
        # [EXPLORAR] epsilon baja de EPS_INICIO a EPS_MIN en el 70% de los episodios
        eps = max(EPS_MIN, EPS_INICIO - (EPS_INICIO - EPS_MIN)*ep/(0.7*EPISODIOS))
        if INICIOS == 'mixtos' and rng.random() < 0.5:   # la mitad empieza en cualquier lado
            x = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-8, 8)])
        else:                               # la otra mitad, colgando
            x = np.array([rng.normal(0, 0.05), 0.0])
        i, j = celda(x)
        for _ in range(PASOS_EPISODIO):
            if rng.random() < eps:
                a = rng.integers(len(ACCIONES))      # explorar: acción al azar
            else:
                a = int(np.argmax(Q[i, j]))          # explotar: la mejor que conoce
            u = ACCIONES[a]
            r = recompensa(x, u)
            x2 = paso(x, u)
            i2, j2 = celda(x2)
            # Q(s,a) <- Q(s,a) + alpha [ r + gamma max_a' Q(s',a') - Q(s,a) ]
            Q[i, j, a] += ALPHA*(r + GAMMA*Q[i2, j2].max() - Q[i, j, a])
            x, i, j = x2, i2, j2
        if (ep + 1) % 100 == 0:
            curva.append((ep + 1, probar(Q, 5.0)[3]))
    return Q, np.array(curva)


# ---------------- probar una política ----------------
def energia_u(x, umax, m):
    """[ENERGIA] bombeo de energía + atrapado (Sesión 3), saturado a umax."""
    E = 0.5*m*L**2*x[1]**2 + m*G*L*(1 - np.cos(x[0]))
    E_top = 2*m*G*L
    if abs(wrap(x[0] - np.pi)) < 0.3 and abs(x[1]) < 3.0:
        e = wrap(x[0] - np.pi)
        u = m*G*L*np.sin(x[0]) - m*L**2*(16*e + 8*x[1])
    else:
        u = (B - 20*(E - E_top))*x[1]
    return float(np.clip(u, -umax, umax))


def probar(Q, T=T_PRUEBA, m=M_PRUEBA, umax=UMAX_PRUEBA, x0=(0.05, 0.0)):
    """Corre la política desde x0; regresa t, theta, u y el retorno."""
    x = np.array(x0, float); t, th, uu, R = [], [], [], 0.0
    for k in range(int(T/DT)):
        if LEY == 'energia':
            u = energia_u(x, umax, m)
        else:
            u = float(np.clip(ACCIONES[int(np.argmax(Q[celda(x)]))], -umax, umax))
        R += recompensa(x, u)
        t.append(k*DT); th.append(x[0]); uu.append(u)
        x = paso(x, u, m)
    return np.array(t), np.array(th), np.array(uu), R


# ---------------- animación ----------------
def animate(t, th, u):
    fig = plt.figure(figsize=(10, 4.5))
    ax0 = fig.add_subplot(1, 2, 1)
    ax1 = fig.add_subplot(2, 2, 2); ax2 = fig.add_subplot(2, 2, 4)
    ax0.set_xlim(-0.4, 0.4); ax0.set_ylim(-0.4, 0.4)
    ax0.set_aspect('equal'); ax0.axis('off'); ax0.set_title(ESCENARIO)
    ax0.plot(0, 0, 'ks', ms=6)
    rod, = ax0.plot([], [], lw=3, color='#1F6F8B')
    bob, = ax0.plot([], [], 'o', ms=14, color='#1F6F8B')
    label = ax0.text(-0.38, -0.36, '')
    curves = []
    for ax, y, lab, c in [(ax1, wrap(th - np.pi), r'$\theta-\pi$ [rad]', '#1F6F8B'),
                          (ax2, u, 'u [N.m]', '#C1666B')]:
        ax.set_xlim(0, t[-1]); pad = 0.1*(y.max() - y.min()) + 0.05
        ax.set_ylim(y.min() - pad, y.max() + pad); ax.set_ylabel(lab)
        curves.append(ax.plot([], [], color=c, lw=1.5)[0])
    ax2.set_xlabel('Tiempo [s]'); fig.tight_layout()
    e = wrap(th - np.pi)

    def update(k):
        x, y = L*np.sin(th[k]), -L*np.cos(th[k])
        rod.set_data([0, x], [0, y]); bob.set_data([x], [y])
        curves[0].set_data(t[:k+1], e[:k+1]); curves[1].set_data(t[:k+1], u[:k+1])
        label.set_text(f't = {t[k]:.1f} s')
        return [rod, bob, label] + curves

    return FuncAnimation(fig, update, frames=len(t), interval=1000*DT, blit=True)


def save_summary(t, th, u, curva):
    """Guarda la curva de aprendizaje y la prueba en <ESCENARIO>.png."""
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    if len(curva):
        axs[0].plot(curva[:, 0], curva[:, 1], color='#4C956C')
    axs[0].set_xlabel('Episodio'); axs[0].set_ylabel('Retorno desde abajo')
    axs[1].plot(t, wrap(th - np.pi), color='#1F6F8B')
    axs[1].set_xlabel('Tiempo [s]'); axs[1].set_ylabel(r'$\theta-\pi$ [rad]')
    axs[2].plot(t, u, color='#C1666B')
    axs[2].set_xlabel('Tiempo [s]'); axs[2].set_ylabel('u [N.m]')
    for ax in axs: ax.grid(alpha=0.3)
    fig.suptitle(ESCENARIO); fig.tight_layout()
    fig.savefig(f'{ESCENARIO}.png', dpi=150); plt.close(fig)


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
    if LEY == 'energia':
        Q, curva = None, np.zeros((0, 2))
    else:
        print(f'Entrenando {EPISODIOS} episodios...')
        Q, curva = entrenar()
        np.save(f'Q_{ESCENARIO}.npy', Q)
    t, th, u, R = probar(Q)
    arriba = np.abs(wrap(th - np.pi)) < 0.3
    llega = t[np.argmax(arriba)] if arriba.any() else None
    se_queda = arriba[-int(2/DT):].all()
    print(f'{ESCENARIO}: retorno {R:.1f}; llega arriba en t = '
          f'{"nunca" if llega is None else f"{llega:.2f} s"}; '
          f'se queda arriba los últimos 2 s: {"sí" if se_queda else "no"}; '
          f'|theta - pi| máx en los últimos 2 s: {np.abs(wrap(th[-100:] - np.pi)).max():.3f} rad')
    save_summary(t, th, u, curva)        # escribe <ESCENARIO>.png
    show(animate(t, th, u))
