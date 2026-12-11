import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,'figures'); os.makedirs(OUT,exist_ok=True)
BLUE='#1F6F8B'; TEAL='#2A9D8F'; SLATE='#55606E'; ROSE='#C1666B'; GREEN='#4C956C'; AMBER='#E9A13B'
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,
 'font.size':8,'axes.labelsize':9,'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.edgecolor':SLATE,'axes.labelcolor':SLATE,'xtick.color':SLATE,'ytick.color':SLATE,
 'axes.linewidth':0.7,'lines.linewidth':1.6,'legend.frameon':False,
 'figure.dpi':200,'savefig.bbox':'tight','savefig.pad_inches':0.02,
 'axes.spines.top':False,'axes.spines.right':False})

SRC=open(os.path.join(HERE,'..','codigo','rl_pendulo.py')).read().split("if __name__")[0]
def load(name):
    ns={}; exec(SRC.replace("ESCENARIO = 'aprender'","ESCENARIO = '%s'"%name),ns); return ns

# ---- entrenar una vez ----
ns=load('aprender'); Q,curva=ns['entrenar'](); w=ns['wrap']
t,th,u,R=ns['probar'](Q)
ne=load('energia'); te,the,ue,Re=ne['probar'](None)

# ---- FIG 1: curva de aprendizaje ----
fig,ax=plt.subplots(figsize=(3.6,1.9))
ax.plot(curva[:,0],curva[:,1],color=GREEN)
Re5=ne['probar'](None,5.0)[3]
ax.axhline(Re5,color=SLATE,lw=0.7,ls='--')
ax.text(curva[-1,0],Re5+90,'bombeo de energía (Sesión 3)',color=SLATE,fontsize=7,ha='right')
ax.set_xlabel('Episodio'); ax.set_ylabel('Retorno desde abajo (5 s)')
fig.savefig(os.path.join(OUT,'fig_rl_curva.pdf')); plt.close(fig)

# ---- FIG 2: aprendido contra bombeo de energía ----
fig,axs=plt.subplots(1,2,figsize=(7.4,1.95)); fig.subplots_adjust(wspace=0.3)
axs[0].plot(te,np.abs(w(the-np.pi)),color=SLATE,ls='--',lw=1.2,label='bombeo de energía')
axs[0].plot(t,np.abs(w(th-np.pi)),color=BLUE,label='política aprendida')
axs[0].set_ylabel('distancia a arriba [rad]'); axs[0].set_yticks([0,np.pi/2,np.pi]); axs[0].set_yticklabels(['0',r'$\pi/2$',r'$\pi$'])
axs[0].legend(loc='upper right')
axs[1].plot(te,ue,color=SLATE,ls='--',lw=1.0); axs[1].plot(t,u,color=ROSE,lw=0.9)
axs[1].set_ylabel(r'$u$ [N$\cdot$m]'); axs[1].set_ylim(-1.45,1.45)
for a in axs: a.set_xlabel('t [s]'); a.set_xlim(0,5)
fig.savefig(os.path.join(OUT,'fig_rl_subida.pdf')); plt.close(fig)

# ---- FIG 3: el mapa de la política ----
NA,NV=Q.shape[:2]
pol=np.argmax(Q,axis=2).T     # filas: velocidad, columnas: ángulo
visit=np.any(Q!=0,axis=2).T
img=np.where(visit,pol,np.nan)
cmap=ListedColormap([ROSE,'#EEEEEE',BLUE])
fig,ax=plt.subplots(figsize=(3.7,2.3))
ext=[-np.pi,np.pi,-ns['VEL_MAX'],ns['VEL_MAX']]
ax.imshow(img,origin='lower',extent=ext,aspect='auto',cmap=cmap,vmin=0,vmax=2,interpolation='nearest')
m,l,g=0.5,0.3,9.81
TH,OM=np.meshgrid(np.linspace(-np.pi,np.pi,300),np.linspace(-16,16,300))
E=0.5*m*l**2*OM**2+m*g*l*(1-np.cos(TH+np.pi))
ax.contour(TH,OM,E,levels=[2*m*g*l],colors='k',linewidths=0.8,linestyles='--')
ax.set_xlabel(r'$\theta-\pi$ [rad]  (0 = arriba)'); ax.set_ylabel(r'$\dot\theta$ [rad/s]')
ax.set_xticks([-np.pi,0,np.pi]); ax.set_xticklabels([r'$-\pi$','0',r'$\pi$'])
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE,label='+1.2'),Patch(color='#EEEEEE',label='0'),Patch(color=ROSE,label='-1.2')],
          loc='center left',bbox_to_anchor=(1.01,0.5),fontsize=7,title='u [N·m]',title_fontsize=7)
fig.savefig(os.path.join(OUT,'fig_rl_politica.pdf')); plt.close(fig)

# ---- números citados en las láminas ----
up=np.abs(w(th-np.pi))<0.3; upe=np.abs(w(the-np.pi))<0.3
print('aprendido: llega',t[np.argmax(up)],'emax ult 2s',np.abs(w(th[-100:]-np.pi)).max(),'R',R)
print('energia:   llega',te[np.argmax(upe)],'emax ult 2s',np.abs(w(the[-100:]-np.pi)).max(),'R',Re)
print('celdas',NA*NV,'valores Q',Q.size,'cambios de u en ult 2s',np.sum(np.diff(u[-100:])!=0))
print('energia R 5s',Re5)
print('curva: primeros',curva[:5,1].round(0),'ultimos',curva[-3:,1].round(0))
