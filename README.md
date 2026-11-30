# Continually Self-Improving AI

Implementación unificada, modular y reproducible del software descrito en la tesis
*Continually Self-Improving AI* (Zitong Yang, Stanford, 2026; arXiv:2603.18073; CC BY 3.0):

| Propiedad | Sistema | Módulo |
|---|---|---|
| P1: adquirir conocimiento nuevo en los pesos | Synthetic Continued Pretraining con EntiGraph | `csia.entigraph` |
| P2: generar su propia señal de entrenamiento | s1 / s1K, Synthetic Bootstrapped Pretraining | `csia.s1`, `csia.sbp` |
| P3: decidir su propio algoritmo de aprendizaje | budget forcing, ejecutor automático de ideas, búsqueda evolutiva | `csia.s1`, `csia.researcher` |

Los cuatro módulos comparten una capa común, `csia.core`: configuración, cliente LLM con caché y presupuesto,
entrenamiento, inferencia y evaluación. `csia.reproduce` reconstruye cada tabla y figura principal de la memoria.

## Demo

![Continually Self-Improving AI: visita guiada con la ejecución real de los cuatro módulos y de csia reproduce, con subtítulos en español](demo.webp)

Visita guiada de 20 minutos (1920×1080, en bucle):
- **Ejecución real.** Cada comando se lanzó de verdad, a escala `smoke`, en un portátil con Windows y sin GPU. Las ejecuciones largas aparecen aceleradas, con su duración real indicada.
- **Recorrido.** La interfaz y la configuración, EntiGraph, s1 y *budget forcing*, SBP, el investigador automático y su *sandbox*, y `csia reproduce`.
- **Sin sonido.** La narración va en los subtítulos.
- **Tamaño.** El fichero pesa unos 30 MB, así que puede tardar en cargar.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Lectura de la memoria, verificación de hiperparámetros y diseño | hecha |
| 1 | Núcleo compartido `csia.core` | hecha |
| 2 | EntiGraph (Cap. 2) | hecha, pendiente de revisión |
| 3 | s1 y *budget forcing* (§3.1 y §4.4) | hecha, pendiente de revisión |
| 4 | Synthetic Bootstrapped Pretraining (§3.2–3.6) | hecha, pendiente de revisión |
| 5 | Investigador automático (Cap. 4) | hecha, pendiente de revisión |
| 6 | Reproducción de tablas y figuras (`csia reproduce`) | hecha, pendiente de revisión |

**Qué está verificado:**
- **CI.** Lint, mypy estricto en `csia.core` y 688 tests en Linux (uno se omite: necesita Docker), sin red ni API reales. Incluye un `smoke` de punta a punta por módulo en CPU y la reconstrucción de 7 resultados.
- **Escala `smoke`.** Las 28 tablas y figuras se construyen a partir de ejecuciones reales del código, con
  modelos diminutos y `MockLLM`. Esas cifras prueban que la cadena funciona, **no** reproducen los números de la
  memoria.
- **Escala `paper`.** Solo se ha ejecutado la Fig. A.3 (teoría del Cap. 2), porque únicamente necesita CPU.

**Qué no se ha ejecutado:** las escalas `dev` y `paper` con GPU, Docker real, vLLM, los LLM de pago y el servicio
Tinker (su código está probado con un SDK simulado). La máquina de desarrollo no tiene GPU ni acceso a Hugging Face. Lo medido y lo que falta está en
[reports/dev_results.md](reports/dev_results.md).

## Documentación

| Documento | Contenido |
|---|---|
| [docs/REPRODUCTION.md](docs/REPRODUCTION.md) | Cada tabla y figura: comandos por escala, hardware, tiempo, coste estimado y estado |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Discrepancias con la memoria y decisiones de implementación (`D-<área>-<n>`); los puntos **[REVISAR]** están pendientes de validar |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Diseño: `core`, módulos, escalas, CLI y pruebas |
| [docs/SECURITY.md](docs/SECURITY.md) | Ejecución de código generado por LLM (*sandboxes*, diffs validados, evaluador protegido) |
| [docs/modules/](docs/modules/) | Guía de cada módulo: mapa memoria → código, comandos y estado |
| [docs/verification/](docs/verification/) | Verificación línea a línea de los hiperparámetros contra la memoria |
| [reports/dev_results.md](reports/dev_results.md) | Resultados medidos, con el equipo y el commit en que se obtuvieron |

## Estructura del repositorio

```
src/csia/
  core/         configuración, cliente LLM (caché, tope de gasto, mock), datos, entrenamiento, inferencia, evaluación
  entigraph/    Cap. 2: síntesis EntiGraph, preentrenamiento continuado, QA, RAG, resúmenes y teoría
  s1/           §3.1 y §4.4: selección de s1K (Algoritmo 2), ajuste fino y budget forcing
  sbp/          §3.2–3.6: emparejado de vecinos, sintetizador y preentrenamiento con cómputo igualado
  researcher/   Cap. 4: entornos, ejecutor con sandbox, búsqueda, RL y análisis
  reproduce/    registro de las 28 tablas y figuras, extractores e informes
configs/<módulo>/<experimento>_{smoke,dev,paper}.yaml
scripts/reproduce/<id>.sh     un script por tabla o figura (generado desde el registro)
reports/                      resultados medidos: <escala>/<id>.{md,json,png} y dev_results.md
docs/                         documentación (en español)
tests/                        unitarios, integración (smoke de cada módulo) y fixtures
```

Los cuatro módulos de la tesis solo dependen de `csia.core`, nunca entre sí (lo comprueba un test).

## Instalación

Requisitos: Python 3.11 y [uv](https://docs.astral.sh/uv/). La escala `smoke` funciona en CPU, en Linux, macOS o Windows (con Git Bash).

```bash
uv sync --extra dev                                        # base + desarrollo: basta para smoke
uv sync --extra dev --extra gpu --extra rag --extra eval   # escalas dev/paper (Linux + GPU)
```

| *Extra* | Para qué |
|---|---|
| `gpu` | vLLM (solo Linux) |
| `rag` | Cohere y sentence-transformers (Tabla 2.4) |
| `ann` | ScaNN para el emparejado de SBP (solo Linux) |
| `eval` | lm-evaluation-harness (Tabla 3.2) |
| `research` | SDK de Docker para los *sandboxes* del investigador |
| `tinker` | RL del ideador con Tinker (Fig. C.1) |
| `plot` | Figuras de `csia reproduce` (ya incluido en `dev`) |
| `cloud`, `tracking` | Almacenamiento S3/GCS y wandb |

**Escalas `dev` y `paper`.** Necesitan, además:
- **Acceso a Hugging Face** para modelos y datos.
- **Claves de API solo en variables de entorno**, nunca en ficheros: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `CO_API_KEY` (Cohere), `TINKER_API_KEY`, y las de los ideadores de la Fig. 4.3 (`GEMINI_API_KEY`, `MOONSHOT_API_KEY`).
- **Datos de los entornos del investigador**, preparados con su `prepare.py` en `$CSIA_ENV_DATA`.

## Uso rápido

```bash
uv run csia --help

# Un smoke de punta a punta por módulo (CPU, MockLLM, de segundos a unos minutos)
uv run csia entigraph run  -c configs/entigraph/quality_smoke.yaml
uv run csia s1 run         -c configs/s1/s1k_smoke.yaml
uv run csia sbp run        -c configs/sbp/scale200b_smoke.yaml
uv run csia researcher search --env toy -c configs/researcher/toy_smoke.yaml

# Plan y coste estimado de un experimento de la memoria, sin ejecutar nada
uv run csia entigraph run -c configs/entigraph/quality_paper.yaml --dry-run

# Línea base del investigador: el código sin modificar, en el sandbox y sin LLM
uv run csia researcher baseline --env toy -c configs/researcher/toy_smoke.yaml

# Reproducir una tabla o figura → reports/<escala>/<id>.{md,json,png}
uv run csia reproduce list
uv run csia reproduce run fig2_2 --scale smoke
bash scripts/reproduce/fig2_2.sh --scale paper --dry-run
uv run csia reproduce report --preface reports/preface.md   # reúne lo medido en reports/dev_results.md
```

**Convenciones:**
- **Opciones comunes.** Cada comando acepta `--config`, `--set clave=valor`, `--dry-run` y `--resume`.
- **Configuraciones.** Heredan unas de otras con `defaults:` y se validan: una clave desconocida es un error.
- **Directorio de ejecución.** Cada ejecución escribe en `artifacts/<módulo>/<nombre>/<nombre>-<hash>/`, junto con la configuración resuelta y un manifiesto (semilla, commit y versiones).
- **Reanudación.** Repetir un comando reanuda las etapas ya terminadas.
- **Idioma.** El código, los *docstrings* y los logs están en inglés; la documentación y los informes, en español.

**Escalas** (detalle en ARCHITECTURE §2):

| Escala | Hardware | Modelos | LLM |
|---|---|---|---|
| `smoke` | CPU | Diminutos, construidos localmente | `MockLLM` |
| `dev` | 1 GPU | Pequeños (Qwen2.5-0.5B/1.5B, ~236M) | API real con tope de gasto |
| `paper` | Clúster | Los de la memoria (Llama 3 8B, Qwen2.5-32B, 3B/6B desde cero…) | API real |

## Seguridad y coste

- **Código generado por LLM.** Solo se ejecuta en un *sandbox* (Docker o Apptainer). El *sandbox* de subproceso queda para el código del *mock* y para el código propio de cada entorno. Los ficheros del evaluador están protegidos y se verifican por *hash*. Ver [docs/SECURITY.md](docs/SECURITY.md).
- **Comandos de pago.** Muestran el coste estimado con `--dry-run` y exigen `--yes` por encima del umbral `cost.confirm_threshold_usd`. Un tope de presupuesto aborta limpiamente, y la caché en disco evita pagar dos veces la misma llamada.
- **Tests.** Nunca usan la red ni API reales (`tests/conftest.py` las bloquea).

## Desarrollo

```bash
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy
uv run pytest -n auto                       # todos los tests de CPU
uv run pytest -m "not slow"                 # solo los rápidos
uv run csia reproduce docs --check          # REPRODUCTION.md y scripts al día con el registro
```

En Linux, `make install lint typecheck test smoke`. Reglas del proyecto: la memoria manda sobre la especificación,
no hay resultados fabricados, cada número de la memoria lleva su cita en el código y los módulos solo dependen de
`csia.core` (ver [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

## Atribución y licencia

Código bajo la licencia Apache-2.0: ver [LICENSE](LICENSE) y [NOTICE](NOTICE).

Los prompts literales, hiperparámetros y valores de referencia proceden de la memoria (CC BY 3.0) y están
citados por sección en el código. Los informes separan siempre lo **medido** de la **referencia (memoria)**.

El código de terceros adaptado, con su licencia, figura en [NOTICE](NOTICE). Los conjuntos de datos se
descargan de sus fuentes oficiales y no se redistribuyen.
