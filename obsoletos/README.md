# Scripts obsoletos

Se conservan como historial. **No se han adaptado a la estructura de carpetas actual**: importan módulos y usan
rutas de cuando todos los scripts estaban en la raíz, así que no funcionan tal cual.

- `chain_p3.py`: elegía automáticamente la configuración de P3 a partir de las evaluaciones de P2 y lanzaba 2 semillas en tmux; lo sustituye `pixeles/launch_p3.sh`, que lanza directamente lr decreciente con 4 semillas.
- `best_game_video.py`: grababa la mejor de varias partidas de un modelo **RAM**; lo sustituye `pixeles/pixel_video.py`, que graba al agente de píxeles (el modelo final).
