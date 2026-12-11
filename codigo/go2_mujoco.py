"""
go2_mujoco.py: Sesión 4, del péndulo al cuadrúpedo.
Diplomado en Control y Aprendizaje, TecNM campus Chihuahua - TAMIU
Descarga: github.com/gfloresc/diplomado-control-aprendizaje, carpeta codigo/

Un Unitree Go2 camina en MuJoCo con una política de locomoción aprendida con PPO
(proyecto HeadPush, entrenada en Isaac Lab). Aquí no se entrena nada: se corre la red
ya entrenada en otro simulador, con el modelo del robot de Unitree, sin reentrenar.

Antes de correrlo (una sola vez), en la carpeta donde está este archivo:
    pip install mujoco onnxruntime numpy pillow
    git clone --depth 1 https://github.com/gfloresc/go2-push
    git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco

Correr con el visor interactivo:
    python go2_mujoco.py              (Windows y Linux)
    mjpython go2_mujoco.py            (Mac: mjpython se instala con mujoco)
Guardar una animación en lugar de abrir el visor:
    python go2_mujoco.py --gif go2.gif
    (en un servidor Linux sin pantalla: MUJOCO_GL=egl python go2_mujoco.py --gif go2.gif)
"""
import argparse, math, os, time
import numpy as np
import mujoco
import onnxruntime as ort

AQUI = os.path.dirname(os.path.abspath(__file__))

# ---------------- 1. Lo que hará el robot ----------------
# [GUION] (duración [s], vx [m/s], vy [m/s], wz [rad/s]); cambia estos renglones
GUION = [(1.0, 0.0, 0.0, 0.0),     # parado
         (3.0, 0.8, 0.0, 0.0),     # adelante
         (2.4, 0.6, 0.0, 0.8),     # vuelta a la izquierda
         (2.6, 0.9, 0.0, 0.0),     # adelante, más rápido
         (2.0, 0.5, 0.0, -0.9),    # vuelta a la derecha
         (1.0, 0.0, 0.0, 0.0)]     # se detiene
# rangos con los que se entrenó la política: vx en [-0.5, 1.0], vy en [-0.5, 0.5], wz en [-1, 1]

# ---------------- 2. Datos de la política (los mismos del entrenamiento) ----------------
# orden de motores del robot y de MuJoCo, y orden que usa la red
SDK = ["FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
       "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf"]
POL = ["FL_hip", "FL_thigh", "FL_calf", "FR_hip", "FR_thigh", "FR_calf",
       "RL_hip", "RL_thigh", "RL_calf", "RR_hip", "RR_thigh", "RR_calf"]
SDK_A_POL = np.array([SDK.index(j) for j in POL])
POL_A_SDK = np.array([POL.index(j) for j in SDK])
Q_NOMINAL = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])  # orden de la red
ESCALA_ACCION, KP, KD = 0.25, 25.0, 0.5     # posición deseada = nominal + 0.25 a; par = PD
DT_POLITICA, DT_SIM = 0.02, 0.005          # la red decide a 50 Hz, la física corre a 200 Hz
ALTURA = 0.27                              # altura del cuerpo que se le pide [m]
LIM = np.array([(-0.5, 1.0), (-0.5, 0.5), (-1.0, 1.0)])


def gravedad_en_cuerpo(q):
    """[ESTADO] dirección de la gravedad vista desde el cuerpo, a partir del cuaternión (w, x, y, z)."""
    w, x, y, z = q
    return np.array([2*(w*y - x*z), -2*(w*x + y*z), -(1 - 2*(x*x + y*y))])


def comando(t):
    for T, vx, vy, wz in GUION:
        if t < T:
            v = np.clip([vx, vy, wz], LIM[:, 0], LIM[:, 1])
            return np.array([*v, ALTURA, 0.0])
        t -= T
    return np.array([0.0, 0.0, 0.0, ALTURA, 0.0])


# piso plano y gris (la escena de Unitree trae escalones)
ESCENA = """<mujoco model="go2 piso plano">
  <include file="go2.xml"/>
  <visual>
    <global offwidth="1280" offheight="720" azimuth="-130" elevation="-20"/>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.3 0.3 0.3" specular="0 0 0"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.86 0.88 0.90" rgb2="0.62 0.66 0.70" width="512" height="3072"/>
    <texture type="2d" name="piso" builtin="checker" mark="edge" rgb1="0.80 0.80 0.79" rgb2="0.70 0.70 0.69"
      markrgb="0.55 0.55 0.55" width="300" height="300"/>
    <material name="piso" texture="piso" texuniform="true" texrepeat="2 2"/>
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0.2 0.3 -1" directional="true" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="piso"/>
  </worldbody>
</mujoco>"""


class Go2:
    def __init__(self, raiz):
        carpeta = os.path.join(raiz, 'unitree_mujoco', 'unitree_robots', 'go2')
        red = os.path.join(raiz, 'go2-push', 'policies', 'locomotion', 'policy.onnx')
        for p in (os.path.join(carpeta, 'go2.xml'), red):
            if not os.path.exists(p):
                raise SystemExit(f'No encuentro {p}. Revisa los dos "git clone" del encabezado.')
        go2 = os.path.join(carpeta, 'escena_plana.xml')
        with open(go2, 'w') as f:
            f.write(ESCENA)
        self.m = mujoco.MjModel.from_xml_path(go2)
        self.m.opt.timestep = DT_SIM
        self.d = mujoco.MjData(self.m)
        self.jq = [self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]] for i in range(12)]
        self.jv = [self.m.jnt_dofadr[self.m.actuator_trnid[i, 0]] for i in range(12)]
        self.red = ort.InferenceSession(red, providers=['CPUExecutionProvider'])
        self.a = np.zeros(12, np.float32)
        self.d.qpos[:3], self.d.qpos[3:7] = [0, 0, 0.30], [1, 0, 0, 0]
        self.d.qpos[self.jq] = Q_NOMINAL[POL_A_SDK]
        self.q_des = Q_NOMINAL[POL_A_SDK].copy()
        mujoco.mj_forward(self.m, self.d)
        self.n_pol = round(DT_POLITICA / DT_SIM)
        self.k = 0

    def paso(self):
        d = self.d
        if self.k % self.n_pol == 0:
            q = d.qpos[self.jq][SDK_A_POL]; dq = d.qvel[self.jv][SDK_A_POL]
            # [OBS] 47 números: giro (3), gravedad (3), comando (5), articulaciones (12+12), última acción (12)
            obs = np.concatenate([d.sensor('imu_gyro').data, gravedad_en_cuerpo(d.sensor('imu_quat').data),
                                  comando(d.time), q - Q_NOMINAL, dq, self.a]).astype(np.float32)
            self.a = self.red.run(None, {'obs': obs[None]})[0][0].astype(np.float32)   # [POLITICA]
            self.q_des = (Q_NOMINAL + ESCALA_ACCION*self.a)[POL_A_SDK]
        # [PD] cada motor sigue su posición deseada, como en el robot real
        d.ctrl[:] = KP*(self.q_des - d.qpos[self.jq]) - KD*d.qvel[self.jv]
        mujoco.mj_step(self.m, d)
        self.k += 1


def guion_total():
    return sum(g[0] for g in GUION)


def con_visor(robot):
    import mujoco.viewer
    with mujoco.viewer.launch_passive(robot.m, robot.d) as v:
        v.cam.distance, v.cam.elevation = 1.6, -18
        while v.is_running() and robot.d.time < guion_total():
            t0 = time.time()
            robot.paso()
            v.cam.lookat[:] = robot.d.qpos[:3]
            v.sync()
            time.sleep(max(0.0, DT_SIM - (time.time() - t0)))


def a_gif(robot, ruta, ancho=520, alto=292, fps=12.5):
    from PIL import Image, ImageDraw, ImageFont
    r = mujoco.Renderer(robot.m, 360, 640)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, az = 1.35, -16, -130.0
    mira = robot.d.qpos[:3].copy(); cada = round(1/fps/DT_SIM); cuadros = []
    try:
        fuente = ImageFont.truetype('DejaVuSans.ttf', 13)
    except OSError:
        fuente = ImageFont.load_default(13)
    while robot.d.time < guion_total():
        robot.paso()
        if robot.k % cada == 0:
            w, x, y, z = robot.d.qpos[3:7]
            rumbo = math.degrees(math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
            az += 0.12*(((rumbo - 130) - az + 180) % 360 - 180)
            mira = 0.8*mira + 0.2*robot.d.qpos[:3]
            cam.azimuth, cam.lookat[:] = az, [mira[0], mira[1], 0.20]
            r.update_scene(robot.d, cam)
            im = Image.fromarray(r.render()).resize((ancho, alto), Image.LANCZOS)
            dib = ImageDraw.Draw(im, 'RGBA')
            dib.rectangle([0, alto - 24, ancho, alto], fill=(255, 255, 255, 215))
            dib.text((9, alto - 20), 'Go2: política aprendida con PPO (Isaac Lab), probada en MuJoCo',
                     font=fuente, fill=(40, 40, 40))
            cuadros.append(im)
    paleta = cuadros[len(cuadros)//2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    cuadros = [c.quantize(palette=paleta, dither=Image.Dither.NONE) for c in cuadros]
    cuadros[0].save(ruta, save_all=True, append_images=cuadros[1:], duration=round(1000/fps), loop=0,
                    optimize=True)
    print(f'{ruta}: {len(cuadros)} cuadros, el robot avanzó {np.hypot(*robot.d.qpos[:2]):.1f} m')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gif', help='guarda una animación en este archivo en lugar de abrir el visor')
    p.add_argument('--raiz', default=AQUI, help='carpeta donde están go2-push y unitree_mujoco')
    args = p.parse_args()
    robot = Go2(args.raiz)
    if args.gif:
        a_gif(robot, args.gif)
    else:
        con_visor(robot)
