import os
import numpy as np, matplotlib
matplotlib.use('Agg')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUT, exist_ok=True)
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

BLUE='#1F6F8B'; TEAL='#2A9D8F'; AMBER='#E9A13B'
SLATE='#55606E'; ROSE='#C1666B'; GREEN='#4C956C'
plt.rcParams.update({
 'pdf.fonttype':42,'ps.fonttype':42,
 'font.size':7,'axes.labelsize':7,'axes.titlesize':7.5,'legend.fontsize':6.2,
 'xtick.labelsize':6.2,'ytick.labelsize':6.2,'axes.edgecolor':SLATE,
 'axes.labelcolor':SLATE,'xtick.color':SLATE,'ytick.color':SLATE,
 'axes.linewidth':0.7,'lines.linewidth':1.4,'legend.frameon':False,
 'figure.dpi':200,'savefig.bbox':'tight','savefig.pad_inches':0.02,
 'axes.spines.top':False,'axes.spines.right':False,
})

m,l,b,g = 0.5,0.3,0.05,9.81
def pend(t,x,u=0.0):
    th,om=x
    return [om,(-g/l)*np.sin(th)-(b/(m*l**2))*om+u/(m*l**2)]

# ---------- FIG 1 : sin(theta) vs theta ----------
fig,ax=plt.subplots(figsize=(2.5,1.45))
th=np.linspace(0,2.0,400)
ax.plot(th,np.sin(th),color=BLUE,label=r'$\sin\theta$')
ax.plot(th,th,color=ROSE,ls='--',label=r'$\theta$')
ax.fill_between(th,np.sin(th),th,color=ROSE,alpha=0.13)
ax.axvline(0.5,color=SLATE,lw=0.6,ls=':')
ax.annotate('error de 5%',xy=(0.5,0.52),xytext=(0.72,0.30),color=SLATE,fontsize=6,
            arrowprops=dict(arrowstyle='-',color=SLATE,lw=0.6))
ax.set_xlabel(r'$\theta$ [rad]'); ax.set_ylim(0,2.0); ax.set_xlim(0,2.0)
ax.legend(loc='upper left')
fig.savefig(os.path.join(OUT,'fig_sin.pdf')); plt.close(fig)

# ---------- FIG 2 : period depends on amplitude (undamped) ----------
fig,ax=plt.subplots(figsize=(3.0,1.6))
def pend_nofric(t,x):
    th,om=x
    return [om,(-g/l)*np.sin(th)]
periods={0.1:1.0995, 3.0:2.8252}
for th0,c in [(0.1,TEAL),(3.0,ROSE)]:
    s=solve_ivp(pend_nofric,[0,6],[th0,0.0],max_step=0.002)
    ax.plot(s.t,s.y[0]/th0,color=c,label=rf'$\theta(0)={th0}$ rad')
    T=periods[th0]
    ax.plot([T],[1.0],'o',color=c,ms=3.5,zorder=5)
    ax.annotate(rf'$T={T:.2f}$ s',xy=(T,1.0),xytext=(T-0.15,1.30),color=c,fontsize=6,
                arrowprops=dict(arrowstyle='->',color=c,lw=0.6))
ax.axhline(0,color=SLATE,lw=0.6)
ax.set_xlim(0,6); ax.set_ylim(-1.25,1.75)
ax.set_xlabel('t [s]'); ax.set_ylabel(r'$\theta(t)\,/\,\theta(0)$')
ax.legend(loc='lower right',ncol=2,fontsize=5.8)
fig.savefig(os.path.join(OUT,'fig_amplitude.pdf')); plt.close(fig)

# ---------- FIG 3 : linear system decay, eigenvalues -1,-2 ----------
fig,ax=plt.subplots(figsize=(2.4,1.4))
A=np.array([[0.,1.],[-2.,-3.]])
s=solve_ivp(lambda t,x:A@x,[0,6],[1.,0.],max_step=0.01)
ax.plot(s.t,s.y[0],color=BLUE,label=r'$x_1$')
ax.plot(s.t,s.y[1],color=AMBER,label=r'$x_2$')
ax.axhline(0,color=SLATE,lw=0.6)
ax.set_xlabel('t [s]'); ax.set_xlim(0,6); ax.legend(loc='lower right',ncol=2)
fig.savefig(os.path.join(OUT,'fig_linear.pdf')); plt.close(fig)

# ---------- FIG 4 : phase portrait of the pendulum ----------
fig,ax=plt.subplots(figsize=(3.4,2.0))
TH,OM=np.meshgrid(np.linspace(-1.2*np.pi,1.2*np.pi,400),np.linspace(-14,14,400))
U=OM; V=(-g/l)*np.sin(TH)-(b/(m*l**2))*OM
ax.streamplot(TH,OM,U,V,color=SLATE,density=0.9,linewidth=0.45,arrowsize=0.6)
for th0 in [0.5,2.0,3.0]:
    s=solve_ivp(lambda t,x:pend(t,x,0.0),[0,6],[th0,0.0],max_step=0.005)
    ax.plot(s.y[0],s.y[1],color=BLUE,lw=1.2)
ax.plot([0],[0],'o',color=GREEN,ms=5.5,zorder=5)
ax.plot([-np.pi,np.pi],[0,0],'o',color=ROSE,ms=5.5,zorder=5)
ax.annotate('estable',xy=(0,0),xytext=(0.35,4.5),color=GREEN,fontsize=6.2)
ax.annotate('silla',xy=(np.pi,0),xytext=(np.pi-1.5,-6.5),color=ROSE,fontsize=6.2)
ax.set_xticks([-np.pi,0,np.pi]); ax.set_xticklabels([r'$-\pi$','0',r'$\pi$'])
ax.set_xlabel(r'$\theta$ [rad]'); ax.set_ylabel(r'$\dot\theta$ [rad/s]')
ax.set_xlim(-1.2*np.pi,1.2*np.pi); ax.set_ylim(-14,14)
fig.savefig(os.path.join(OUT,'fig_phase.pdf')); plt.close(fig)

# ---------- FIG 5 : friction vs no friction (energy) ----------
fig,ax=plt.subplots(figsize=(2.7,1.5))
for bb,c,lab in [(0.05,BLUE,r'$b=0.05$'),(0.0,AMBER,r'$b=0$')]:
    def p2(t,x,bb=bb):
        th,om=x
        return [om,(-g/l)*np.sin(th)-(bb/(m*l**2))*om]
    s=solve_ivp(p2,[0,6],[1.0,0.0],max_step=0.005)
    ax.plot(s.t,s.y[0],color=c,label=lab)
ax.axhline(0,color=SLATE,lw=0.6)
ax.set_xlabel('t [s]'); ax.set_ylabel(r'$\theta$ [rad]'); ax.set_xlim(0,6)
ax.legend(loc='lower right',ncol=2)
fig.savefig(os.path.join(OUT,'fig_friction.pdf')); plt.close(fig)

# ---------- numeric checks for the lab answers ----------
print("--- verificaciones del laboratorio ---")
for th0 in [0.1,3.0,np.pi-0.05]:
    s=solve_ivp(lambda t,x:pend(t,x,0.0),[0,20],[th0,0.0],max_step=0.01)
    print(f"tau=0, th0={th0:.3f} -> th(20)={s.y[0][-1]: .4f}")
def upd(t,x,kp=5.,kd=1.): return -kp*x[0]-kd*x[1]
for th0 in [0.1,3.0]:
    s=solve_ivp(lambda t,x:pend(t,x,upd(t,x)),[0,20],[th0,0.0],max_step=0.01)
    print(f"PD,   th0={th0:.3f} -> th(20)={s.y[0][-1]: .4f}")

# ---------- FIG 6 : PD upright, gain threshold kp vs m*g*l ----------
fig,ax=plt.subplots(figsize=(2.6,1.5))
for kp,c,lab in [(1.0,ROSE,r'$k_p=1$'),(5.0,GREEN,r'$k_p=5$')]:
    def f(t,x,kp=kp):
        th,om=x; u=-kp*(th-np.pi)-1.0*om
        return [om,(-g/l)*np.sin(th)-(b/(m*l**2))*om+u/(m*l**2)]
    s=solve_ivp(f,[0,10],[np.pi-0.05,0.0],max_step=0.01)
    ax.plot(s.t,s.y[0],color=c,label=lab)
ax.axhline(np.pi,color=SLATE,lw=0.7,ls='--')
ax.text(6.4,np.pi+0.12,r'objetivo $\pi$',color=SLATE,fontsize=6)
ax.set_xlabel('t [s]'); ax.set_ylabel(r'$\theta$ [rad]'); ax.set_xlim(0,10)
ax.legend(loc='lower left',ncol=2)
fig.savefig(os.path.join(OUT,'fig_upright.pdf')); plt.close(fig)
print('fig_upright done')

# ---------- FIG 7 : what control is asked to achieve ----------
fig,ax=plt.subplots(figsize=(2.9,1.6))
t=np.linspace(0,10,1200)
ref=np.where(t<1,0,1.0)
wn,z=2.2,0.45
tt=np.clip(t-1,0,None)
y=np.where(t<1,0,1-np.exp(-z*wn*tt)*(np.cos(wn*np.sqrt(1-z**2)*tt)
      + z/np.sqrt(1-z**2)*np.sin(wn*np.sqrt(1-z**2)*tt)))
y=y+0.06*np.exp(-0.6*np.clip(t-6,0,None))*(t>6)
ax.axhspan(0.95,1.05,color=GREEN,alpha=0.13)
ax.plot(t,ref,color=SLATE,ls='--',lw=1.0,label='referencia')
ax.plot(t,y,color=BLUE,label='respuesta')
ax.annotate('sobrepaso',xy=(2.05,1.20),xytext=(2.5,1.42),color=ROSE,fontsize=6,
            arrowprops=dict(arrowstyle='->',color=ROSE,lw=0.6))
ax.annotate('perturbación',xy=(6.2,1.05),xytext=(6.0,1.35),color=AMBER,fontsize=6,
            arrowprops=dict(arrowstyle='->',color=AMBER,lw=0.6))
ax.text(8.4,0.80,'banda de tolerancia',color=GREEN,fontsize=6,ha='right')
ax.set_xlabel('t [s]'); ax.set_ylabel('salida'); ax.set_ylim(-0.05,1.6); ax.set_xlim(0,10)
ax.legend(loc='lower right',ncol=2)
fig.savefig(os.path.join(OUT,'fig_specs.pdf')); plt.close(fig)
print('fig_specs done')
