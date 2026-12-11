import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,'figures'); os.makedirs(OUT,exist_ok=True)
BLUE='#1F6F8B'; TEAL='#2A9D8F'; SLATE='#55606E'; ROSE='#C1666B'; GREEN='#4C956C'; AMBER='#E9A13B'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,
 'font.size':8,'axes.labelsize':9,'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.edgecolor':SLATE,'axes.labelcolor':SLATE,'xtick.color':SLATE,'ytick.color':SLATE,
 'axes.linewidth':0.7,'lines.linewidth':1.6,'legend.frameon':False,
 'figure.dpi':200,'savefig.bbox':'tight','savefig.pad_inches':0.02,
 'axes.spines.top':False,'axes.spines.right':False})

SRC=open(os.path.join(HERE,'..','codigo','lyapunov_pendulo.py')).read().split("if __name__")[0]
def run(name,T=None,extra=None):
    s=SRC.replace("ESCENARIO = 'bombeo'","ESCENARIO = '%s'"%name)
    if extra: s=s.replace("ESCENARIOS = {","ESCENARIOS = {'%s': dict(%s),"%(name,extra))
    if T: s=s.replace("T_FIN, H, FPS = 15.0","T_FIN, H, FPS = %s"%float(T))
    ns={}; exec(s,ns); tc,(t,th,u,V)=ns['simular'](); return tc,t,th,u,V,ns
m,l,g,b=0.5,0.3,9.81,0.05; ETOP=2*m*g*l
def E(th,om): return 0.5*m*l**2*om**2+m*g*l*(1-np.cos(th))
def ticks_pi(ax):
    ax.set_yticks([0,np.pi/2,np.pi]); ax.set_yticklabels(['0',r'$\pi/2$',r'$\pi$'])

# ---- FIG 1: the libre pendulum, energia and phase plane ----
_,t,th,u,V,_=run('libre'); _,t0,th0,u0,V0,_=run('libre_sin_friccion')
fig,axs=plt.subplots(1,2,figsize=(7.4,2.1),gridspec_kw={'width_ratios':[1,1.15]}); fig.subplots_adjust(wspace=0.32)
axs[0].plot(t0,V0,color=SLATE,ls='--',label=r'$b=0$: $E$ constante')
axs[0].plot(t,V,color=BLUE,label=r'$b=0.05$: $E$ baja')
axs[0].axhline(ETOP,color=ROSE,lw=0.7,ls=':'); axs[0].text(6.5,ETOP+0.08,r'$E_{top}=2mg\ell$',color=ROSE,fontsize=7.5)
axs[0].set_xlim(0,12); axs[0].set_ylim(0,3.3); axs[0].set_xlabel('t [s]'); axs[0].set_ylabel('E [J]')
axs[0].legend(loc='center right')
# phase plane: rebuild a fine trajectory
x=np.array([2.5,0.0]); H=0.001; P=[x.copy()]
for k in range(12000):
    f=lambda x:np.array([x[1],(-m*g*l*np.sin(x[0])-b*x[1])/(m*l**2)])
    k1=f(x);k2=f(x+H/2*k1);k3=f(x+H/2*k2);k4=f(x+H*k3); x=x+H/6*(k1+2*k2+2*k3+k4); P.append(x.copy())
P=np.array(P)
TH,OM=np.meshgrid(np.linspace(-np.pi,np.pi,300),np.linspace(-14,14,300))
cs=axs[1].contour(TH,OM,E(TH,OM),levels=[0.25,0.75,1.5,2.25,ETOP,3.6],colors=SLATE,linewidths=0.5,alpha=0.6)
axs[1].contour(TH,OM,E(TH,OM),levels=[ETOP],colors=ROSE,linewidths=0.9)
axs[1].plot(P[:,0],P[:,1],color=BLUE,lw=1.2)
axs[1].plot([2.5],[0],'o',color=BLUE,ms=4); axs[1].plot([0],[0],'*',color=GREEN,ms=8)
axs[1].plot([-np.pi,np.pi],[0,0],'x',color=ROSE,ms=6,mew=1.5)
axs[1].set_xlabel(r'$\theta$ [rad]'); axs[1].set_ylabel(r'$\dot\theta$ [rad/s]')
axs[1].set_xticks([-np.pi,-np.pi/2,0,np.pi/2,np.pi]); axs[1].set_xticklabels([r'$-\pi$',r'$-\pi/2$','0',r'$\pi/2$',r'$\pi$'])
axs[1].text(2.55,1.0,'inicio',color=BLUE,fontsize=7); axs[1].text(-2.6,11.5,r'$E=E_{top}$',color=ROSE,fontsize=7)
fig.savefig(os.path.join(OUT,'fig6_energy.pdf')); plt.close(fig)

# ---- FIG 2: Design 1, PD + gravity compensation ----
fig,axs=plt.subplots(1,2,figsize=(7.4,2.0)); fig.subplots_adjust(wspace=0.3)
for name,tg,c,lab in [('sostener_lado',np.pi/2,BLUE,r'$\theta_d=\pi/2$'),('sostener_120',2*np.pi/3,TEAL,r'$\theta_d=2\pi/3$'),
                      ('sostener_arriba',np.pi,GREEN,r'$\theta_d=\pi$'),('sostener_m_errada',np.pi/2,ROSE,r'$\theta_d=\pi/2$, $m=0.6$')]:
    _,t,th,u,V,_=run(name)
    axs[0].plot(t,th,color=c,label=lab); axs[1].plot(t,u,color=c,lw=1.2)
    if name!='sostener_m_errada': axs[0].axhline(tg,color=c,lw=0.6,ls=':')
ticks_pi(axs[0]); axs[0].set_xlim(0,3); axs[1].set_xlim(0,3)
axs[0].set_ylabel(r'$\theta$ [rad]'); axs[1].set_ylabel(r'$u$ [N$\cdot$m]')
for a in axs: a.set_xlabel('t [s]')
axs[0].legend(loc='lower right',fontsize=7)
fig.savefig(os.path.join(OUT,'fig6_pdg.pdf')); plt.close(fig)

# ---- FIG 3: Design 2, swing-up by energia pumping (1.2 N.m) ----
fig,axs=plt.subplots(1,3,figsize=(7.6,1.95)); fig.subplots_adjust(wspace=0.38)
tc,t,th,u,V,ns=run('bombeo',T=4)
axs[0].plot(t,th,color=BLUE); axs[1].plot(t,np.sqrt(2*V),color=GREEN); axs[2].plot(t,u,color=ROSE,lw=1.2)
for a in axs:
    a.axvline(tc,color=SLATE,lw=0.6,ls=':'); a.set_xlim(0,4); a.set_xlabel('t [s]')
axs[0].text(tc+0.08,-2.2,'atrapado',fontsize=7,color=SLATE)
axs[0].set_yticks([-np.pi,0,np.pi]); axs[0].set_yticklabels([r'$-\pi$','0',r'$\pi$']); axs[0].set_ylabel(r'$\theta$ [rad]')
axs[1].set_ylabel(r'$|E-E_{top}|$ [J]'); axs[2].set_ylabel(r'$u$ [N$\cdot$m]')
axs[2].axhline(-1.4715,color=SLATE,lw=0.6,ls='--'); axs[2].text(2.2,-1.42,r'$-mg\ell$',fontsize=7,color=SLATE)
axs[2].set_ylim(-1.6,0.6)
fig.savefig(os.path.join(OUT,'fig6_swing.pdf')); plt.close(fig)

# ---- numerical checks quoted on the slides ----
for name in ['libre','libre_sin_friccion','libre_arriba','sostener_lado','sostener_120','sostener_arriba','sostener_m_errada',
             'bombeo','bombeo_sin_atrapar','bombeo_suave','bombeo_debil','bombeo_en_reposo']:
    tc,t,th,u,V,_=run(name)
    print(f"{name:15s} theta_end {th[-1]:+.3f} V_end {V[-1]:.4f} max|u| {np.abs(u).max():.2f} catch {tc}")
print('E(2.5,0)=',E(2.5,0),' b/k=',0.05/20,' E_top=',ETOP)
