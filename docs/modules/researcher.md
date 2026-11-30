# Módulo `csia.researcher`: investigador automático con búsqueda guiada por ejecución

Implementa el Capítulo 4 y el Apéndice C de la memoria.
- **Ideador.** Un LM propone ideas en lenguaje natural.
- **Ejecutor automático.** Las convierte en diffs de código y las ejecuta en un *sandbox*; un evaluador protegido las puntúa.
- **Métodos de búsqueda.** Best-of-N, búsqueda evolutiva (Algoritmo 1) y RL optimizan `env.value(idea)` (§4.2.1).

Las decisiones y discrepancias están en [DECISIONS.md](../DECISIONS.md): D-RES-1 a D-RES-15 (Fase 0) y D-RES-16 en adelante (Fase 5). La verificación línea a línea, con el Algoritmo 1 transcrito y las tablas de referencia, está en [verification/researcher.md](../verification/researcher.md). La seguridad (ejecución de código generado por un LLM) se documenta en [SECURITY.md](../SECURITY.md).

## Mapa memoria → código

| Memoria | Código |
|---|---|
| §4.2.1, Fig. 4.2: `ResearchEnv` con `context()` y `value()` | `env/base.py`, `env/ai_env.py` |
| §4.2.1: entornos GRPO y nanoGPT; `toy` (propio, no está en la memoria) | `envs/{toy,grpo,nanogpt}/` |
| §4.2.2, Fig. 4.1: Implementer → Scheduler → Worker | `executor/` |
| §4.2.2: 10 diffs en paralelo, ≤ 2 auto-revisiones, primer diff que aplica | `executor/implementer.py`, `executor/diffs.py` |
| Seguridad: *sandbox*, diffs validados, evaluación protegida | `sandbox/`, `executor/diffs.py`, `executor/worker.py` |
| §4.3, App. C.1: ideas `[Experiment]` / `[Code Changes]` | `ideator/` |
| §4.3: best-of-N, tasa de finalización, media y mejor | `search/best_of_n.py`, `search/metrics.py` |
| §4.5.1, Algoritmo 1: búsqueda evolutiva con a(t) | `search/evolutionary.py`, `search/schedule.py` |
| §4.5.3, Fig. 4.7: best-of-N frente a búsqueda con el mismo presupuesto | `search/best_of_n.py` (`budget_curve`) |
| §4.6, Tabla 4.2: hiperparámetro frente a algorítmica | `analysis/classify.py` |
| App. C.2, Fig. C.1: RL con recompensa de ejecución | `rl/grpo.py` |
| Fig. 4.3, 4.6, 4.7, C.1 y tablas | `analysis/report.py`, `references.yaml` |

## Comandos

```
csia researcher search     -c <yaml> [--env toy|grpo|nanogpt] [--stop-after-epoch K] [--dry-run] [--yes] [--no-resume]
csia researcher best-of-n  -c <yaml>      # §4.3; con best_of_n.budgets, la curva de la Fig. 4.7
csia researcher rl         -c <yaml>      # App. C.2 (backends mock | hf | tinker, D-RES-27)
csia researcher baseline   -c <yaml> [--dry-run]   # β: el código sin modificar en el sandbox, sin LLM (D-RES-26)
csia researcher time-to-target -c <yaml> --of baseline|best [--target 3.28]   # Tabla 4.1, nanoGPT (D-RES-26)
csia researcher analyze    -c <yaml> [--dry-run]   # Tabla 4.2 (juez LLM), informes y reports/trajectories.jsonl
csia researcher implement | schedule | work -c <yaml> [--until-idle]   # los tres servicios por separado
```

- **Coste.** Los comandos de pago muestran una estimación con `--dry-run` y exigen `--yes` por encima de `cost.confirm_threshold_usd`. La estimación del ejecutor es una cota superior: supone que todas las muestras se revisan dos veces.
- **Reanudación.** `search` reanuda por épocas (D-RES-17). `--no-resume` renombra la búsqueda anterior y no la borra.

**Directorio de ejecución.** `<storage_root>/researcher/<name>/<name>-<hash>/` contiene:
- `executor/`: `ideas/`, `pending/` (zip + metadatos), `runs/<run_key>/` (registros y resultado), `results/` y la cola SQLite;
- `search/`, `best_of_n/` y `rl/`: épocas en JSONL;
- `reports/`.

## Entornos

| Entorno | Tarea | `value` | Recursos | Línea base |
|---|---|---|---|---|
| `toy` | MLP de NumPy sobre espirales (D-RES-20) | exactitud de validación | 1 CPU, 120 s | 0,351 (medida) |
| `grpo` | GRPO sobre Qwen2.5-Math-1.5B en MATH (D-RES-23) | máximo de exactitud sobre MATH test entre los *checkpoints* | 1 GPU, 2 h | 0,480 (Tabla 4.1) |
| `nanogpt` | GPT-2 124M en FineWeb, 25 min (D-RES-24) | 1/pérdida de validación, token a token | 8 GPU, 30 min | pérdida 3,255 (Fig. 4.3) |

- **Estructura.** Cada entorno tiene `ENV.md`, `resources.yaml`, `editable/` (con `run.sh` y sus hiperparámetros) y `protected/` (evaluador, que nunca se muestra ni se puede editar, verificado por *hash*).
- **Datos.** Se preparan fuera del *sandbox*, con red, mediante `prepare.py`, y se montan en solo lectura desde `$CSIA_ENV_DATA/<env>/{public,heldout}` (D-RES-22).
- **Más detalle.** Las imágenes Docker y las decisiones de cada entorno están en [src/csia/researcher/envs/README.md](../../src/csia/researcher/envs/README.md).

## Escalas

- **`smoke`** (`toy_smoke.yaml`, ~1 min). `MockLLM` hace de ideador, ejecutor y juez, con *sandbox* de subproceso; está permitido solo porque el código lo escribe el mock.
  - El ejecutor simulado escribe diffs reales sobre el código del `toy` y corrompe algunos primeros intentos para forzar la auto-revisión.
  - Algunas ideas fallan a propósito:
    - un paquete inexistente;
    - una descarga de red, que el *sandbox* bloquea;
    - la edición de `eval.sh`, que la validación rechaza.
  - Resultado: 4 épocas de 6 ideas, de 0,446 a 0,986, frente a una línea base de 0,351.
- **`dev`** (`toy_dev.yaml`): el `toy` con un LLM real y Docker. Es de pago.
- **`paper`** (`grpo_paper.yaml`, `nanogpt_paper.yaml`): los valores de la memoria. N = 50 / 80, 10 lotes incluido D₀, 10 diffs por idea con ≤ 2 revisiones, Docker con GPU y comparación best-of-N {80, 160, 240}. Para el RL, grupo 256 / 128 y 40 / 68 épocas.

Las referencias de la memoria (Fig. 4.3, 4.6, 4.7, C.1 y Tablas 4.1 y 4.2) solo aparecen en los informes a escala `paper`, con `analysis.reference_model` fijado.

## Estado

**Verificado en CPU** en Windows (la CI de Linux lo ejecuta en cada *push*):
- validación de diffs y rechazo de ficheros protegidos, rutas absolutas, `..`, enlaces simbólicos y binarios;
- el *sandbox* de subproceso: red bloqueada, límites y *timeout* con muerte del árbol de procesos, entorno limpio;
- detección de manipulación de los ficheros protegidos;
- ≤ 2 auto-revisiones, primer diff aplicable por índice e idempotencia;
- los servicios distribuidos;
- el Algoritmo 1 con a(t), D⁺ vacío y reanudación;
- best-of-N, el clasificador y el RL con política simulada;
- la lógica de los evaluadores de GRPO (calificador) y de nanoGPT (token a token frente a modelos con fugas);
- el *smoke* de punta a punta.

**No ejecutado** (sin GPU, Docker ni acceso a HF):
- los entornos `grpo` y `nanogpt` de verdad (entrenamiento, vLLM, imágenes, `prepare.py`);
- Docker y Apptainer reales;
- el RL con `hf` sobre un modelo grande;
- Tinker contra el servicio real (el SDK solo se ha probado simulado; la disposición de los datos se comprobó con sus tipos reales);
- `time-to-target` en nanoGPT de verdad (probado con un entorno de prueba);
- los LLM reales.

## Reproducción de las tablas y figuras

`csia reproduce run <id> --scale smoke|dev|paper` reconstruye cada resultado de este módulo. Los comandos, el hardware, el tiempo, el coste y el estado de cada uno están en [REPRODUCTION.md](../REPRODUCTION.md), y las decisiones en DECISIONS §10.
