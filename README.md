# Diplomado en Control y Aprendizaje

**TecNM campus Chihuahua · Texas A&M International University (TAMIU)**

Dr. Gerardo Flores (RAPTOR Lab, TAMIU) · Dr. Abraham E. Rodríguez Mata (TecNM Chihuahua)

<p align="center">
  <img src="media/go2_mujoco.gif" width="620" alt="Unitree Go2 caminando en MuJoCo con una política aprendida por refuerzo">
</p>

Curso corto de cuatro sesiones que lleva un mismo sistema, el péndulo actuado, desde su modelo hasta una política aprendida por refuerzo. Las tres primeras sesiones construyen el control basado en modelo (simulación, seguimiento, Lyapunov); la cuarta resuelve el mismo problema sin modelo, con Q-learning, y compara ambos caminos.

<p align="center">
  <img src="media/control_vs_rl.gif" width="760" alt="El mismo péndulo sube con control por energía y con Q-learning">
</p>

El mismo péndulo, dos caminos: a la izquierda, un controlador diseñado con energía y Lyapunov (Sesión 3); a la derecha, una política que aprendió a subirlo por prueba y error, sin conocer el modelo (Sesión 4).

## Sesiones

| Sesión | Tema | Láminas | Laboratorio |
|---|---|---|---|
| 1 | Modelo y simulación: espacio de estados, no linealidad, simulación numérica | [`sesion1.pdf`](laminas/sesion1.pdf) | `laboratorio1.py`, `modelo_pendulo.py` |
| 2 | Seguimiento de trayectorias: par calculado, error del modelo, saturación | [`sesion2.pdf`](laminas/sesion2.pdf) | `seguimiento_pendulo.py` |
| 3 | Energía y Lyapunov: estabilidad, LaSalle, subida por bombeo de energía | [`sesion3.pdf`](laminas/sesion3.pdf) | `lyapunov_pendulo.py` |
| 4 | Aprendizaje por refuerzo: Q-learning tabular para el péndulo, y el salto a un cuadrúpedo | [`sesion4.pdf`](laminas/sesion4.pdf) | `rl_pendulo.py`, `go2_mujoco.py` |

Todos los laboratorios usan el mismo péndulo: $m = 0.5$ kg, $\ell = 0.3$ m, $b = 0.05$ N·m·s.

## Aprender a subir el péndulo

<p align="center">
  <img src="media/aprendiendo.gif" width="760" alt="Políticas de Q-learning con 300, 1000 y 3000 episodios de entrenamiento">
</p>

Con 300 episodios la política todavía no sube el péndulo; con más experiencia aprende a bombear energía y a sostenerlo arriba. Esto es lo que se programa en el laboratorio de la Sesión 4.

## Del péndulo al cuadrúpedo: un Go2 en MuJoCo

La animación de arriba es un Unitree Go2 con una política de locomoción aprendida con PPO en Isaac Lab (proyecto [HeadPush](https://github.com/gfloresc/go2-push)), corriendo en MuJoCo con el modelo del robot de Unitree, sin reentrenar. Es el mismo ciclo de la Sesión 4: el estado pasa de 2 números a 47 y la tabla se vuelve una red neuronal.

Para correrlo en tu computadora (no requiere GPU), desde la carpeta `codigo/`:

```bash
pip install mujoco onnxruntime numpy pillow
git clone --depth 1 https://github.com/gfloresc/go2-push
git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco

python go2_mujoco.py              # Windows y Linux: abre el visor de MuJoCo
mjpython go2_mujoco.py            # Mac (mjpython se instala con mujoco)
python go2_mujoco.py --gif go2.gif   # sin visor: guarda la animación
```

Cambia la lista `GUION` al inicio del archivo para pedirle otras velocidades. Para entrenar una política propia hace falta GPU; el [cuaderno de locomoción de MuJoCo Playground](https://colab.research.google.com/github/google-deepmind/mujoco_playground/blob/main/rss2025/learning/notebooks/locomotion.ipynb) entrena un Unitree Go1 en Google Colab con GPU.

## Estructura

```
laminas/   PDFs de las cuatro sesiones
codigo/    laboratorios en Python (uno por sesión)
latex/     fuentes Beamer, estilo prediplo.sty y scripts que generan las figuras
media/     animaciones de este README (hacer_gifs.py las del péndulo; la del Go2 sale de codigo/go2_mujoco.py --gif)
```

## Cómo correr los laboratorios

Requisitos: Python 3.9 o más reciente con `numpy`, `scipy` y `matplotlib`.

```bash
pip install numpy scipy matplotlib
cd codigo
python seguimiento_pendulo.py
```

Cada archivo de las sesiones 2 a 4 tiene un diccionario `ESCENARIOS` y una variable `ESCENARIO` al inicio: cambia la clave para correr otro caso de las láminas. Las marcas entre corchetes en los comentarios (por ejemplo `[QLEARNING]` o `[ENERGIA]`) son las que citan las láminas. También corren en Google Colab copiando el archivo en una celda.

El laboratorio de la sesión 4 entrena 3000 episodios en unos 30 s en una laptop; guarda la tabla Q en `Q_<escenario>.npy` y una figura de resumen.

## Recompilar las láminas

```bash
cd latex
python makefigs_s1.py   # y s2, s3, s4: regeneran figures/
pdflatex sesion1.tex    # dos veces
```

Los scripts `makefigs_s2.py` a `makefigs_s4.py` importan el código de `../codigo/`, así que las figuras siempre coinciden con lo que obtiene el alumno.

## Origen

Las sesiones 1 a 3 son una adaptación al español del curso SENG 5360 Intelligent Control (TAMIU), ver [intelligent-control-tamiu](https://github.com/gfloresc/intelligent-control-tamiu). La sesión 4 es nueva y cierra con el proyecto HeadPush ([go2-push](https://github.com/gfloresc/go2-push)).

Material de uso académico. Si lo reutilizas, cita a los autores.
