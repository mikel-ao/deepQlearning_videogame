# Deep Q-Learning en Demon Attack (RAM y píxeles)

![Partida de ejemplo del mejor modelo (píxeles + CNN + LR decreciente)](videos/demo.gif)

*Partida de ejemplo del mejor modelo: 72.736 ± 3.358 puntos de media en 100 partidas nuevas.*

Agente DQN en PyTorch que aprende a jugar a **Demon Attack** de Atari (`ALE/DemonAttack-v5`). Primero con la
**RAM de la consola (128 bytes)** como estado y una red densa; después con la **imagen de la pantalla** y una red
convolucional.

El código parte de la guía *"DQN PyTorch Beginners Tutorial: Flappy Bird"* y añade experimentos para estabilizar el
aprendizaje, una forma fiable de elegir el mejor modelo y herramientas para aprender de partidas humanas.

📄 **Informe completo:** [`informe/informe_dqn_demon_attack.pdf`](informe/informe_dqn_demon_attack.pdf)

## Resultado final

**72.736 ± 3.358 puntos** de media (± error estándar) en **100 partidas nuevas**, que no se usaron para elegir el
modelo. Mediana: 76.952.

- Modelo: **píxeles + CNN + learning rate decreciente** (de 1e-4 a 1e-5), **25 millones de pasos**.
  Es el snapshot de 22 M pasos de la semilla 12 ([`models/best_pixels.pt`](models/best_pixels.pt)).
- **37 veces la media humana del proyecto** (1.961 ± 277, 12 partidas del autor en las mismas condiciones) y
  59 veces el mejor agente de RAM (1.239 ± 143).
- Vídeos del agente: [`videos/`](videos/).

| Etapa | Mejor modelo |
|---|---|
| RAM + MLP (5 series de ajustes) | 1.239 ± 143 |
| Píxeles + CNN (DQN) | ≈ 11.000 |
| + lr decreciente, 10 M pasos | 41.722 ± 4.762 |
| + lr decreciente, 25 M pasos | **72.736 ± 3.358** |

Las conclusiones principales son tres. La representación pesa más que el algoritmo: los ajustes sobre la RAM movieron
la media un 25 %, mientras que los píxeles la multiplicaron por ≈ 6. El learning rate decreciente es el cambio
decisivo con píxeles. Y para evaluar bien, se reevalúan los snapshots y se separa la selección (30 partidas) de la
confirmación (100 partidas nuevas).

## Estructura del repositorio

```
ram/          Fase RAM: agente, red, replay, hiperparámetros, evaluación, series de experimentos y vídeos
pixeles/      Fase píxeles: DQN con CNN (simple y vectorizado), selección final, generalización y vídeo
humano/       Partidas humanas: grabación, behavior cloning y las demostraciones grabadas (demos/)
informe/      Informe en LaTeX y PDF, figuras y el script que las genera
models/       Los mejores modelos confirmados de cada fase
results/      CSV de las reevaluaciones de snapshots (copiados de runs/) y de la selección final
videos/       Vídeos del mejor agente de píxeles
obsoletos/    Scripts sustituidos por otros, conservados como historial (ver su README)
runs/         (no está en Git) logs, checkpoints, snapshots y evaluaciones que generan los entrenamientos
```

Todos los scripts se ejecutan **desde la raíz del repositorio**, por ejemplo `python ram/agent.py ...`. Las rutas a
`runs/`, `models/`, `videos/`, `humano/demos/` y `ram/hyperparameters.yml` se calculan a partir de la ubicación de cada
script, así que también funcionan desde otra carpeta. Las rutas que se pasan como argumento (p. ej. `--model`) son
relativas a la carpeta desde la que se ejecuta.

La variable de entorno `DQN_RUNS_DIR` permite usar otra carpeta en lugar de `runs/` (útil para pruebas):

```bash
DQN_RUNS_DIR=/tmp/prueba python ram/agent.py demonattack_long --train
```

> `.gitignore` excluye `*.pt` y `*.mp4`. Los modelos de `models/` y los vídeos de `videos/` se añadieron con
> `git add -f`.

## Instalación

```bash
conda create -n dql python=3.11
conda activate dql
pip install "gymnasium[atari]" torch pyyaml matplotlib pillow "imageio[ffmpeg]" pygame opencv-python
```

`opencv-python` lo necesita `gym.wrappers.AtariPreprocessing` (`pixeles/pixel_dqn.py`, `generalization.py` y
`pixel_video.py`). Los entrenamientos con píxeles se hicieron en un entorno `dqlgpu` con la misma lista de paquetes
y PyTorch con CUDA.

## Qué hace cada script

### `ram/`

| Archivo | Qué hace |
|---|---|
| `agent.py` | Entrenamiento y prueba. Incluye el entorno con apilado opcional, ε-greedy, replay, DQN / Double DQN, red objetivo, pérdida de vida como terminal, evaluación periódica, snapshots, checkpoints y gráfica. También las opciones de las series 3–5: 3 acciones, partidas humanas, margen DQfD, arranque desde estados del emulador, castigo por esquinas, clipping, Polyak, n-step, dueling, Munchausen y lr decreciente. |
| `dqn.py` | La red: MLP de dos capas ocultas (y variante dueling) de la RAM normalizada a un valor Q por acción. |
| `experience_replay.py` | Replay memory: cola de tamaño fijo con muestreo aleatorio. |
| `hyperparameters.yml` | Un bloque por experimento: `demonattack_*` (fase 1), `ss4_long_*` (fase 2) y `b2_*` … `b5_*` (series 2b–5). |
| `eval_snapshots.py` | Reevalúa snapshots con muchas partidas y semillas fijas. El CSV (`runs/<set>_snapshot_eval_g30.csv`) acumula resultados, y el mejor se copia como `runs/<set>_best_confirmed_g30.pt`. |
| `compare_groups.py` | Compara grupos de entrenamientos (todas sus semillas) a partir de las reevaluaciones. |
| `resumen.py` | Tabla con el estado de cada entrenamiento en curso (episodio, media, mejor evaluación, velocidad, % en la pared). |
| `make_batch2.py` … `make_batch5.py` | Generan los bloques de las series 2b a 5 en `hyperparameters.yml`. Se ejecutan una sola vez. |
| `run_long.sh` | Lanza en tmux los entrenamientos largos de la fase 2. |
| `make_video.py` | MP4 de progreso, con una partida por snapshot. |
| `test_env.py` | Comprobación rápida del entorno con acciones aleatorias (abre una ventana). |

### `pixeles/`

| Archivo | Qué hace |
|---|---|
| `pixel_dqn.py` | DQN con píxeles (CNN de Mnih et al., 84×84 en gris, 4 imágenes) con un solo entorno. Subcomandos `train`, `eval` y `watch`. Los entrenamientos `px_*` (P1). |
| `pixel_vec.py` | El mismo DQN con varios entornos en paralelo (`AtariVectorEnv`) para aprovechar la GPU. Subcomandos `train` y `eval`; opción `--lr-end` para el lr decreciente. Los entrenamientos `pv_*` (P2) y `p3_*` (P3). |
| `launch_p3.sh` | Lanza en tmux P3: lr decreciente, 4 semillas (11–14), 25 M pasos, cada una con su evaluación automática al terminar. |
| `final_select.py` | Selección final en dos pasos: los mejores snapshots según 30 partidas, reevaluados con 100 partidas nuevas. Escribe `runs/final_selection.csv` y copia el ganador en `models/best_pixels.pt`. |
| `check_lengths.py` | Cuenta cuántas partidas terminan por el límite de tiempo de 27.000 pasos y no porque el agente pierda. |
| `generalization.py` | Evalúa el mejor modelo en otras dificultades y modos del juego, sin reentrenar. |
| `pixel_video.py` | Vídeo de una partida (o de un tramo) del agente de píxeles; por defecto, `models/best_pixels.pt`. |

### `humano/`

| Archivo | Qué hace |
|---|---|
| `record_human.py` | Jugar con el teclado y grabar demostraciones en `humano/demos/`: RAM, acciones y estados del emulador (dentro del `.npz`). Opción de vidas infinitas. |
| `train_bc.py` | Behavior cloning: la red de `ram/dqn.py` entrenada para imitar las partidas humanas. |
| `play_clone.py` | Ver o evaluar un clon cambiando cómo elige la acción (`--sample`, `--stay-bias`). |
| `demos/` | Las partidas humanas grabadas: 12 partidas normales y una sesión con vidas infinitas (~49.000 pasos). |

### `informe/`

| Archivo | Qué hace |
|---|---|
| `informe_dqn_demon_attack.tex` / `.pdf` | El informe. |
| `figuras.py` | Genera `informe/figuras/*.pdf` a partir de `results/`: `python informe/figuras.py`. |

## Cómo reproducir cada fase

Los resultados de cada entrenamiento (log, gráfica, checkpoint, snapshots y evaluaciones) se guardan en `runs/`.
Los CSV de evaluación que se citan aquí están copiados en `results/`.

### Fase 1: experimentos RAM en el Mac

```bash
python ram/agent.py demonattack_stable_stack4 --train        # nombre = bloque de ram/hyperparameters.yml
python ram/eval_snapshots.py demonattack_stack4 --every 50 --games 20
python ram/agent.py demonattack_stack4 --model models/demonattack_stack4_best_confirmed.pt   # verlo jugar
python ram/make_video.py demonattack_stack4 --every 200 --max-steps 1500
```

### Fase 2: entrenamientos largos con varias semillas

```bash
bash ram/run_long.sh                 # sesión tmux "dqn" con ss4_long_s1..s4, lr5e5 y ddqn_s1
tmux attach -t dqn                   # Ctrl+b n: siguiente ventana; Ctrl+b d: salir sin pararlos
python ram/resumen.py                # una fila por entrenamiento
python ram/eval_snapshots.py ss4_long_s3 --every 100
```

`run_long.sh` fija `OMP_NUM_THREADS=1` y `MKL_NUM_THREADS=1`, y los bloques usan `torch_threads: 1`, para que los
procesos no compitan por los núcleos. Cada uno ocupa ~1,5 GB de RAM con una replay de 500.000.

### Series 2b a 5 (RAM)

Los bloques ya están en `ram/hyperparameters.yml`. Los `make_batch*.py` solo hacen falta para regenerarlos en un YAML
nuevo (se niegan a ejecutarse si los bloques ya existen). Cada entrenamiento se lanza igual que en la fase 2, y los
grupos se comparan con `compare_groups.py`:

```bash
python ram/agent.py b4_mdqn_s1 --train
python ram/eval_snapshots.py b4_mdqn_s1 --every 200
python ram/compare_groups.py --groups ss4_long b4_clip b4_tau b4_n3 b4_duel b4_mdqn b4_lrdec
python ram/compare_groups.py --groups ss4_long b4_mdqn b4_lrdec b5_mdqn_lrdec --seeds s1 s2 s3 s4 s5 s6
```

### Partidas humanas

```bash
python humano/record_human.py                     # partidas normales
python humano/record_human.py --infinite-lives    # para llegar a oleadas avanzadas
python humano/train_bc.py --fire-always --out models/bc_fire.pt
python humano/play_clone.py models/bc_fire.pt --sample --games 30
```

### Fase píxeles (P1, P2, P3) y modelo final

```bash
# P1: un solo entorno (px_*): DQN y Munchausen, 2 semillas
python pixeles/pixel_dqn.py train px_dqn_s1 --seed 1
python pixeles/pixel_dqn.py train px_mdqn_s1 --seed 1 --munchausen

# P2: entornos en paralelo (pv_*): DQN y lr decreciente, 10 M pasos
python pixeles/pixel_vec.py train pv_dqn_s3 --seed 3
python pixeles/pixel_vec.py train pv_lrd_s1 --seed 1 --lr-end 1e-5

# P3: lr decreciente, 25 M pasos, semillas 11–14 (en tmux, con evaluación automática)
bash pixeles/launch_p3.sh

# Reevaluar los snapshots de cada entrenamiento (30 partidas)
python pixeles/pixel_vec.py eval p3_lrd_s12 --games 30

# Selección final: top 5 según las 30 partidas, confirmados con 100 partidas nuevas -> models/best_pixels.pt
python pixeles/final_select.py --top 5 --games 100

# Análisis y vídeo
python pixeles/check_lengths.py models/best_pixels.pt --games 30
python pixeles/generalization.py --model models/best_pixels.pt
python pixeles/pixel_video.py --start 9000 --seconds 60
```

La configuración exacta de cada entrenamiento con píxeles queda guardada en `runs/<nombre>_config.json`.

### Figuras del informe

```bash
python informe/figuras.py           # lee results/ y escribe informe/figuras/
```

## Detalle de la fase RAM

### Montaje

| Elemento | Valor |
|---|---|
| Estado | RAM de 128 bytes (uint8, normalizada a [0, 1]); con `frame_stack: 4`, 4 estados apilados = 512 entradas |
| Red | MLP 128 → 256 → 256 → 6 (ReLU), un valor Q por acción (512 → 256 → 256 → 6 con 4 estados) |
| Replay memory | 100.000 transiciones, se empieza a entrenar con 10.000 (500.000 y 50.000 en los entrenamientos largos) |
| Optimización | lotes de 32, una actualización cada 4 pasos |
| Descuento | γ = 0,99 |
| Optimizador | Adam, lr = 1e-4 |
| Exploración | ε-greedy, ε de 1 a 0,05 multiplicando por 0,995 en cada episodio (llega al mínimo hacia el episodio 600) |
| Recompensa | recortada a ±1 (`sign(r)`) |
| Red objetivo | copia de la red de política cada 1.000 pasos (10.000 desde los experimentos `stable`) |
| Pérdida | MSE (Huber desde los experimentos `stable`) |

Hardware: un **MacBook Air M2** (solo CPU, ~2.500 pasos/s) para la fase 1 y las partidas humanas, y una estación
**Ubuntu** (Xeon E5-2697A v4, 16 núcleos, 64 GB, RTX 5060) para las series 2–5 en CPU (hasta 15 en paralelo) y para
todo lo de píxeles en GPU.

### Fase 1: experimentos en el Mac

Media de la puntuación por episodio (sin recortar) durante el entrenamiento, ± error estándar. Una semilla por
experimento.

| Experimento | Cambio | Media ep. 500–1000 | Media ep. 1000–1500 |
|---|---|---|---|
| `long` (DQN base) | — | 269 ± 9 | 301 ± 11 |
| `ddqn` | Double DQN | 267 ± 9 | 269 ± 11 |
| `stack4` | 4 estados RAM apilados | 275 ± 9 | 307 ± 12 |
| `stable` | perder vida = terminal, Huber, red objetivo cada 10.000 pasos | 312 ± 12 | 341 ± 13 |
| `stable_stack4` | `stable` + 4 estados (solo 1.000 episodios) | 358 ± 14 | — |

Cada experimento corresponde a un bloque de `ram/hyperparameters.yml` con el prefijo `demonattack_`. El mejor agente
de esta fase es el snapshot del episodio 400 de `stack4`: **1.218 ± 80** en 30 partidas con ε = 0
([`models/demonattack_stack4_best_confirmed.pt`](models/demonattack_stack4_best_confirmed.pt)).

### Fase 2: entrenamientos largos con varias semillas

Configuración `stable_stack4`, replay de 500.000 y 10.000 episodios previstos, en 6 entrenamientos paralelos.
Mejor snapshot confirmado de cada uno (30 partidas, mismas semillas, ε = 0; media ± error estándar):

| Entrenamiento | Mejor snapshot | Media | Peor / mejor partida |
|---|---|---|---|
| `ss4_long_s3` | ep 1.100 | **1.239 ± 143** | 150 / 3.315 |
| `ss4_long_s2` | ep 4.900 | **1.199 ± 143** | 325 / 4.690 |
| `ss4_long_lr5e5` (lr 5e-5) | ep 2.400 | 1.058 ± 101 | 100 / 2.020 |
| `ss4_long_s4` | ep 700 | 1.032 ± 85 | 310 / 2.000 |
| `ss4_long_s1` | ep 1.400 | 788 ± 97 | 120 / 2.020 |
| `ss4_long_ddqn_s1` (Double DQN) | ep 700 | 737 ± 70 | 70 / 1.660 |

- **Es repetible:** las 4 semillas de la misma configuración producen modelos de 790–1.240.
- **Los picos son estrechos:** el snapshot anterior y el posterior al mejor rinden mucho menos
  (s4: 215 → **1.032** → 231). Por eso el modelo se elige reevaluando snapshots, nunca el último.
- A veces el agente **se esconde en una esquina**: sobrevive hasta el límite de 27.000 pasos disparando hacia
  arriba y hace unos 70 puntos.

### Series 2b a 5

| Serie | Qué se probó | Resultado |
|---|---|---|
| 2b (`b2_*`) | lr 5e-5 y 2,5e-5, castigo −1 al perder vida, red objetivo cada 30.000 pasos | 1.004 ± 128; ninguno sube el techo |
| 3 (`b3_*`) | 3 acciones, partidas humanas en el replay, margen DQfD, arranque desde estados humanos, castigo por esquinas | ninguna mejora a la base (media de snapshots 410) |
| 4 (`b4_*`) | gradient clipping, red objetivo suave, n-step, dueling, Munchausen, lr decreciente | solo Munchausen (+25 %, media 514, ningún snapshot escondido) y lr decreciente (+9 %) |
| 5 (`b5_*`) | más semillas de Munchausen y lr decreciente, Munchausen + lr decreciente y Munchausen + castigo por esquinas | se paró antes de terminar para dedicar la máquina a píxeles |

Ninguna de las variantes de RAM superó el techo de ≈ 1.250 puntos.

### Partidas humanas y behavior cloning

12 partidas del autor: **1.961 ± 277 puntos** (máximo 4.220), en las mismas condiciones que el agente (`v5`, sticky
actions 0,25). Hay además una sesión con vidas infinitas (18.560 puntos) para llegar a oleadas avanzadas.

| Clon (`humano/train_bc.py`) | Media (30 partidas) | Qué hace |
|---|---|---|
| Clases balanceadas | 0 | Se va a la esquina y no dispara nunca |
| Sin balancear | 184 ± 57 | Nivel aleatorio |
| Disparo siempre activo (`--fire-always`) | 731 ± 98 | Dispara quieto, casi no esquiva |

El clon copia las teclas pero no ve sus consecuencias, así que no aprende cuándo apartarse.

## Detalle de la fase píxeles

Mismas condiciones de juego. Entrada: 4 imágenes de 84×84 en gris. Red: la CNN de Mnih et al. (3 convoluciones + 512).
Valores: medias de 30 partidas, en miles de puntos.

| Grupo | Semillas | Media de snapshots (≥ 2 M) | Mejor snapshot por semilla |
|---|---|---|---|
| DQN | 4 | 7,4 | 11,2 / 10,5 / 9,6 / 9,1 |
| Munchausen | 2 | 7,0 | 9,5 / 11,4 |
| lr decreciente, 10 M | 3 | 16,9 | 53,3 / 41,8 / 34,2 |
| lr decreciente, 25 M | 4 | 25,8 | 46,4 / 71,9 / 63,5 / 58,9 |

Selección final (`pixeles/final_select.py`): los 5 mejores snapshots según 30 partidas, reevaluados con 100
partidas nuevas. El ganador mantiene su resultado (71.928 → **72.736**), mientras que otros bajan (semilla 13:
63.479 → 53.895). Ese es el efecto que corrige separar la selección de la confirmación. La tabla completa está en
[`results/final_selection.csv`](results/final_selection.csv).

## Limitaciones

- Pocas semillas por configuración (2–4); las diferencias de menos de ≈ 15 % no son concluyentes.
- 25 M pasos frente a los 50 M del paper de DQN. La comparación con sus cifras es solo orientativa: su protocolo no
  usa sticky actions y evalúa con ε = 0,05.
- La referencia humana es una sola persona, en 12 partidas.
- El límite de 30 minutos corta el 30 % de las partidas del mejor modelo, así que su media es una cota inferior.

## Fuentes

- Guía *"DQN PyTorch Beginners Tutorial: Flappy Bird"*, base de la estructura del código.
- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518, 529–533.
- Machado, M. C. et al. (2018). *Revisiting the Arcade Learning Environment*. JAIR, 61, 523–562.
- Vieillard, N., Pietquin, O. y Geist, M. (2020). *Munchausen reinforcement learning*. NeurIPS.
- Hester, T. et al. (2018). *Deep Q-learning from Demonstrations*. AAAI.
