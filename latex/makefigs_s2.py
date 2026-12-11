import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,'figures'); os.makedirs(OUT,exist_ok=True)
BLUE='#1F6F8B'; TEAL='#2A9D8F'; SLATE='#55606E'; ROSE='#C1666B'; GREEN='#4C956C'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,
 'font.size':8,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.edgecolor':SLATE,'axes.labelcolor':SLATE,'xtick.color':SLATE,'ytick.color':SLATE,
 'axes.linewidth':0.7,'lines.linewidth':1.6,'legend.frameon':False,
 'figure.dpi':200,'savefig.bbox':'tight','savefig.pad_inches':0.02,
 'axes.spines.top':False,'axes.spines.right':False})

SRC=open(os.path.join(HERE,'..','codigo','seguimiento_pendulo.py')).read().split("if __name__")[0]
def run(name):
    ns={}; exec(SRC.replace("ESCENARIO = 'subida'","ESCENARIO = '%s'"%name),ns)
    return ns['simular']()
def finish(ax,ylab,xlab=True):
    ax.axhline(0,color=SLATE,lw=0.6,ls=':'); ax.set_xlim(0,6); ax.set_ylabel(ylab)
    if xlab: ax.set_xlabel('t [s]')

# ---- FIG 1: regulation versus tracking ----
t,th,thd,u=run('sostener_arriba'); t2,th2,thd2,u2=run('seno')
fig,axs=plt.subplots(1,2,figsize=(7.4,1.9)); fig.subplots_adjust(wspace=0.3)
axs[0].plot(t,thd,ls='--',color=SLATE,label=r'deseado $\theta_d$')
axs[0].plot(t,th,color=BLUE,label=r'real $\theta$')
axs[0].set_title('regulación: sostener un punto',fontsize=8.5,color=SLATE)
axs[0].set_yticks([0,np.pi/2,np.pi]); axs[0].set_yticklabels(['0',r'$\pi/2$',r'$\pi$'])
axs[1].plot(t2,thd2,ls='--',color=SLATE); axs[1].plot(t2,th2,color=BLUE)
axs[1].set_title('seguimiento: seguir un camino',fontsize=8.5,color=SLATE)
finish(axs[0],r'$\theta$ [rad]'); finish(axs[1],r'$\theta$ [rad]')
axs[0].legend(loc='lower right')
fig.savefig(os.path.join(OUT,'fig5_regtrack.pdf')); plt.close(fig)

# ---- FIG 2: swing-up camino, computed torque versus PD + feedforward ----
runs=[('subida',GREEN,'par calculado'),('subida_pd_alto',ROSE,r'PD + prealimentación, $k_p=64$'),
      ('subida_pd',SLATE,r'PD + prealimentación, $k_p=16$')]
fig,axs=plt.subplots(1,2,figsize=(7.4,2.0)); fig.subplots_adjust(wspace=0.3)
first=True
for name,c,lab in runs:
    t,th,thd,u=run(name)
    if first: axs[0].plot(t,thd,ls='--',color='k',lw=1,label=r'deseado $\theta_d$'); first=False
    axs[0].plot(t,th,color=c,label=lab); axs[1].plot(t,u,color=c,lw=1.2)
axs[0].set_yticks([0,np.pi/2,np.pi]); axs[0].set_yticklabels(['0',r'$\pi/2$',r'$\pi$'])
finish(axs[0],r'$\theta$ [rad]'); finish(axs[1],r'$u$ [N$\cdot$m]')
axs[0].legend(loc='lower right',fontsize=7.5)
fig.savefig(os.path.join(OUT,'fig5_swing.pdf')); plt.close(fig)

# ---- FIG 3: wrong mass while holding horizontal ----
fig,ax=plt.subplots(figsize=(4.2,2.0))
for name,c,lab in [('pesado',ROSE,r'$k_p=16$'),('pesado_k_alto',BLUE,r'$k_p=64$'),
                   ('pesado_integral',GREEN,r'$k_p=16$ + integral')]:
    t,th,thd,u=run(name); ax.plot(t,th-thd,color=c,label=lab)
finish(ax,r'$e=\theta-\theta_d$ [rad]'); ax.set_ylim(-0.6,0.45); ax.set_xlim(0.5,6)
ax.legend(loc='lower right')
fig.savefig(os.path.join(OUT,'fig5_heavy.pdf')); plt.close(fig)

# ---- FIG 4: the motor limit ----
fig,axs=plt.subplots(1,2,figsize=(7.4,1.9)); fig.subplots_adjust(wspace=0.3)
for name,c,lab in [('subida',GREEN,r'$u_{\max}=3$ N$\cdot$m'),('subida_limitada',ROSE,r'$u_{\max}=1.2$ N$\cdot$m')]:
    t,th,thd,u=run(name)
    axs[0].plot(t,th,color=c,label=lab); axs[1].plot(t,u,color=c,lw=1.2)
axs[0].plot(t,thd,ls='--',color='k',lw=1)
axs[1].axhline(1.2,color=ROSE,lw=0.6,ls='--'); axs[1].axhline(1.4715,color=SLATE,lw=0.6,ls='--')
axs[1].text(4.2,1.52,r'$mg\ell$',fontsize=7.5,color=SLATE)
axs[0].set_yticks([0,np.pi/2,np.pi]); axs[0].set_yticklabels(['0',r'$\pi/2$',r'$\pi$'])
finish(axs[0],r'$\theta$ [rad]'); finish(axs[1],r'$u$ [N$\cdot$m]')
axs[0].legend(loc='lower right',fontsize=7.5)
fig.savefig(os.path.join(OUT,'fig5_limited.pdf')); plt.close(fig)

# ---- numerical checks quoted on the slides ----
for name in ['sostener_arriba','seno','subida','subida_pd','subida_pd_alto','pesado','pesado_k_alto',
             'pesado_integral','pesado_subida','subida_limitada','subida_rapida']:
    t,th,thd,u=run(name); e=th-thd
    print(f"{name:18s} max|e| {np.abs(e).max():.3f}  e(3s) {e[t>=3][0]:+.3f}  e(6s) {e[-1]:+.4f}"
          f"  max|u| {np.abs(u).max():.2f}  theta(6s) {th[-1]:.3f}")
m,l,g,b=0.5,0.3,9.81,0.05
print('par en la horizontal, subida de 3 s:', m*g*l + b*(np.pi/2)*(np.pi/3))
print('offset formula, 20% heavier, kp=16:', (0.5-0.6)*g/l/(0.5*16))
