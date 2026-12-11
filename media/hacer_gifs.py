"""
hacer_gifs.py: genera las animaciones del README (media/*.gif).
Usa el mismo simulador y el mismo Q-learning de codigo/rl_pendulo.py.
    cd media && python hacer_gifs.py      (unos 50 s)
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..', 'codigo'))
import rl_pendulo as rl

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                     'font.size': 11, 'axes.linewidth': 0.8})
AZUL, ROJO, GRIS = 'b', 'r', '0.55'
FPS, T = 25, 6.0
CADA = int(round(1/(FPS*rl.DT)))          # pasos de simulación por cuadro


def correr(ley, Q=None):
    rl.LEY = ley
    t, th, u, _ = rl.probar(Q, T=T)
    rl.LEY = 'q'
    return t[::CADA], th[::CADA]


def dibujar_pendulo(ax, titulo, color):
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('0.8')
    ax.set_title(titulo, fontsize=11, pad=4)
    ax.plot([-0.25, 0.25], [0, 0], color='0.3', lw=3, solid_capstyle='round', zorder=1)
    ax.plot([0, 0], [0, 1], ls=(0, (3, 3)), color=GRIS, lw=0.9)   # posición deseada
    estela, = ax.plot([], [], color=color, lw=1.2, alpha=0.35)
    varilla, = ax.plot([], [], color='k', lw=3, solid_capstyle='round', zorder=2)
    masa, = ax.plot([], [], 'o', ms=15, mfc=color, mec='k', mew=1.0, zorder=3)
    ax.plot(0, 0, 'o', ms=5, color='k', zorder=4)
    return estela, varilla, masa


def mover(art, th, k):
    estela, varilla, masa = art
    x, y = np.sin(th[:k+1]), -np.cos(th[:k+1])
    a = max(0, k - 12)
    estela.set_data(x[a:], y[a:])
    varilla.set_data([0, x[-1]], [0, y[-1]])
    masa.set_data([x[-1]], [y[-1]])


def guardar(anim, nombre):
    ruta = os.path.join(AQUI, nombre)
    anim.save(ruta, writer=PillowWriter(fps=FPS))
    print(f'{nombre}: {os.path.getsize(ruta)/1e6:.2f} MB')


# ---------------- 1. control contra aprendizaje ----------------
print('Entrenando la política (3000 episodios)...')
rl.EPISODIOS = 3000
Q3000, _ = rl.entrenar()
t, th_e = correr('energia')
_, th_q = correr('q', Q3000)

fig = plt.figure(figsize=(8.0, 4.3), dpi=90)
gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1], hspace=0.2, wspace=0.03,
                      left=0.08, right=0.98, top=0.92, bottom=0.12)
a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
p1 = dibujar_pendulo(a1, 'Control por energía (Sesión 3)', AZUL)
p2 = dibujar_pendulo(a2, 'Q-learning, sin modelo (Sesión 4)', ROJO)
ag = fig.add_subplot(gs[1, :])
err = lambda th: np.abs(rl.wrap(th - np.pi))
ag.set_xlim(0, T); ag.set_ylim(0, 3.4); ag.grid(alpha=0.3, lw=0.5)
ag.set_xlabel('Tiempo [s]', labelpad=1); ag.set_ylabel(r'$|\theta-\pi|$ [rad]')
l1, = ag.plot([], [], color=AZUL, ls='-.', lw=1.6, label='Energía')
l2, = ag.plot([], [], color=ROJO, lw=1.6, label='Q-learning')
ag.legend(loc='upper right', fontsize=9, frameon=True, edgecolor='0.7')
reloj = fig.text(0.5, 0.965, '', ha='center', va='center', fontsize=10, color='0.3')

def cuadro(k):
    mover(p1, th_e, k); mover(p2, th_q, k)
    l1.set_data(t[:k+1], err(th_e[:k+1])); l2.set_data(t[:k+1], err(th_q[:k+1]))
    reloj.set_text(f'$t = {t[k]:.1f}$ s')
    return []

fps_extra = list(range(len(t))) + [len(t) - 1]*FPS      # pausa de 1 s al final
guardar(FuncAnimation(fig, cuadro, frames=fps_extra, blit=False), 'control_vs_rl.gif')
plt.close(fig)

# ---------------- 2. aprendiendo a subir ----------------
politicas = []
for n in (300, 1000):
    print(f'Entrenando con {n} episodios...')
    rl.EPISODIOS = n
    politicas.append((n, rl.entrenar()[0]))
politicas.append((3000, Q3000))
trayectorias = [(n, correr('q', Q)[1]) for n, Q in politicas]

fig, ejes = plt.subplots(1, 3, figsize=(8.4, 3.2), dpi=90)
fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.03, wspace=0.05)
colores = [GRIS, AZUL, ROJO]
arts = [dibujar_pendulo(ax, f'{n} episodios', c)
        for ax, (n, _), c in zip(ejes, trayectorias, colores)]
reloj = fig.text(0.5, 0.955, '', ha='center', va='center', fontsize=10, color='0.3')

def cuadro2(k):
    for a, (_, th) in zip(arts, trayectorias):
        mover(a, th, k)
    reloj.set_text(f'Q-learning con más o menos experiencia   $\\cdot$   $t = {t[k]:.1f}$ s')
    return []

guardar(FuncAnimation(fig, cuadro2, frames=fps_extra, blit=False), 'aprendiendo.gif')
plt.close(fig)
