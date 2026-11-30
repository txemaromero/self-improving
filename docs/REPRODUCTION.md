# Reproducción de los resultados de la memoria

Cada una de las 28 tablas y figuras principales de la memoria tiene:
- **Una entrada en el registro** `src/csia/reproduce/results/<módulo>.yaml`. Recoge los comandos `csia` que la producen en cada escala, el hardware, el tiempo y el coste.
- **Un extractor** en `src/csia/reproduce/extract/<módulo>.py`, que reconstruye la tabla o la figura a partir de los directorios de ejecución. Solo lee ficheros: no entrena, no muestrea y no llama a ningún LLM.
- **Un script** `scripts/reproduce/<id>.sh`, generado a partir del registro.

Las decisiones de esta fase están en [DECISIONS.md](DECISIONS.md) §10 (D-REP-1 a D-REP-6).

## Uso

```bash
csia reproduce list                                  # resultados, escalas y hardware
csia reproduce show fig2_2                           # comandos, hardware, tiempo y coste por escala
csia reproduce run fig2_2 --scale smoke              # ejecuta los pasos y escribe reports/smoke/fig2_2.{md,json,png}
csia reproduce run fig2_2 --scale paper --dry-run    # plan y coste estimado de cada paso, sin ejecutar
csia reproduce run --all --scale smoke               # todos los resultados con plan smoke
csia reproduce run fig2_2 --render-only              # reconstruye a partir de ejecuciones existentes
csia reproduce report                                # reúne reports/*/ en reports/dev_results.md
csia reproduce docs [--check]                        # regenera (o comprueba) estas tablas y los scripts
bash scripts/reproduce/fig2_2.sh --scale smoke       # lo mismo que `csia reproduce run fig2_2`
```

- **Pasos.** Cada paso es un proceso `python -m csia.cli …`. Los *pipelines* se reanudan por etapas (`_SUCCESS`), así que los resultados que comparten ejecución no la repiten.
- **Opciones reenviadas.** `--dry-run` y `--yes` se pasan a los pasos que las aceptan. Por encima del umbral de `cost.confirm_threshold_usd`, los comandos de pago siguen exigiendo `--yes`.
- **Si falta algo.** Cuando un resultado no se puede construir con las ejecuciones disponibles (por ejemplo, la config `smoke` omite la etapa que lo alimenta), se escribe `reports/<escala>/<id>.json` con `ok: false` y el motivo, sin Markdown ni figura.

## Cómo leer las columnas

- **Estado.** Se basa en evidencia. Un resultado cuenta como reproducido en una escala solo si existe `reports/<escala>/<id>.json` con `ok: true`, escrito por `csia reproduce run` en este repositorio. Si no, figura «no ejecutado».
- **Medido frente a memoria.** Los informes separan siempre la columna Medido de la columna Referencia (memoria). En las figuras, los valores de la memoria se dibujan con marcadores huecos y línea discontinua, y la leyenda dice «(memoria)». Los puntos leídos de una figura se marcan como aproximados (D-REP-5).
- **Tiempo.** Hay tres casos:
  - lo que la memoria declara se cita con su línea (por ejemplo, «41 h de CPT en 8×H100, Ap. A.2, L4007»);
  - lo que no declara se estima con la base explícita (D-REP-2): entrenamiento ≈ 6·N·D FLOPs al 40 % de MFU en H100 bf16 (989 TFLOP/s densos), y generación a partir de los tokens y del rendimiento citado;
  - las escalas `smoke` dan el tiempo medido en esta máquina (CPU de 12 núcleos lógicos, sin GPU).
- **Coste.** Es solo el de las API de LLM (D-REP-3); el alquiler de GPU no se valora.
  - Sale del `--dry-run` del módulo cuando funciona sin datos descargados, o de tokens × precio de `src/csia/core/llm/pricing.yaml` (con su fecha).
  - Si el modelo de la memoria no tiene precio verificado (GPT-4-Turbo, GPT-5, Claude 4.5; D-LLM-4), se da el coste con un modelo de la tabla en su lugar, y se dice cuál.
  - `smoke` usa `MockLLM`: $0.
- **Escalas.** Son tres:
  - `smoke`: CPU, modelos diminutos y `MockLLM`; valida la cadena completa, no los números;
  - `dev`: 1 GPU con LLM reales;
  - `paper`: los modelos y presupuestos de la memoria.

  Algunos resultados no dependen de GPU (la teoría del Cap. 2), así que su plan `paper` corre en CPU.

## Estado actual

En esta máquina no hay GPU y Hugging Face es inaccesible (D-ENV-2). Por eso:
- se han ejecutado todos los planes `smoke`;
- se han ejecutado los planes `paper` que solo necesitan CPU;
- ningún plan `dev` se ha ejecutado.

El informe de lo medido está en [reports/dev_results.md](../reports/dev_results.md).

## Resultados

<!-- BEGIN: generado por `csia reproduce docs`; no editar a mano -->

### Capítulo 2: EntiGraph (`csia.entigraph`)

| Resultado | Script | Hardware (paper) | Tiempo (paper) | Coste API (paper) | Estado |
|---|---|---|---|---|---|
| **Fig. 2.2**: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M) | [`fig2_2.sh`](../scripts/reproduce/fig2_2.sh) | 8×H100 por punto de la rejilla (Ap. A.2, L4003); scale_paper.yaml reparte la rejilla con Slurm | estimación a 6090 tok/s (Ap. A.2, L4003–4007): rejilla de EntiGraph ~91 h (1,99B tokens de CPT; el punto de 455M ~46 h con el 10 % de replay, 41 h según la memoria sin contarlo), rejilla de Rephrase ~5,3 h y Raw CPT 0,3 h; sin la evaluación | la rejilla de EntiGraph usa el corpus publicado de 455M (D-EG-26): sin coste de síntesis (generarlo de nuevo con quality_paper.yaml: ~$5.750 con claude-sonnet-5-5 en lugar de gpt-4-turbo, D-LLM-4); ~$590 por los 38M de Rephrase con claude-sonnet-5-5; Raw CPT no usa LLM | [smoke (2026-11-27)](../reports/smoke/fig2_2.md) |
| **Fig. 2.3**: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano | [`fig2_3.sh`](../scripts/reproduce/fig2_3.sh) | 8×H100 (Ap. A.2, L4003) | estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria) + 11 h de instruct (250M tokens, L3996) y Raw CPT 0,3 h + 11 h de instruct; sin la evaluación | sin coste de síntesis (corpus publicado de EntiGraph, D-EG-26); ~$16 por resumidor para el juez GPT-4 (Ap. A.7.2; 675 peticiones con 75 artículos), estimado con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4) | [smoke (2026-11-27)](../reports/smoke/fig2_3.md) |
| **Fig. 2.4**: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct | [`fig2_4.sh`](../scripts/reproduce/fig2_4.sh) | 8×H100 por punto de la rejilla (Ap. A.2); vLLM con Llama 3.1 8B Instruct para los brazos débiles | estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h (EntiGraph con GPT-4-Turbo) + ~79 h (EntiGraph con Llama 3.1, 334M tokens, L1526) + ~5,3 h (Rephrase con Llama 3.1) de CPT; la generación con vLLM y la evaluación no se estiman | el brazo de GPT-4-Turbo usa el corpus publicado, generado con GPT-4-Turbo (D-EG-26): sin coste de síntesis; los brazos con Llama 3.1 8B Instruct no usan API (exigen `--yes`: un modelo local no tiene precio) | [smoke (2026-11-27)](../reports/smoke/fig2_4.md) |
| **Fig. 2.5**: Escalado de EntiGraph CPT en Coursera Exam QA | [`fig2_5.sh`](../scripts/reproduce/fig2_5.sh) | 8×H100 (Ap. A.2, L4003) | estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~6,4 h de CPT para la rejilla de EntiGraph y ~2,2 h para Rephrase; sin la evaluación | estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4), con 15 transcripciones de 124K tokens en total (L1638): ~$455 por los 32M tokens de EntiGraph y ~$400 por los 22M de Rephrase (L1648) | [smoke (2026-11-27)](../reports/smoke/fig2_5.md) |
| **Fig. 2.6**: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT | [`fig2_6.sh`](../scripts/reproduce/fig2_6.sh) | 8×H100 por punto de la rejilla (Ap. A.2); Slurm (scale_paper.yaml) | estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h de CPT para los 9 puntos (1,99B tokens); sin la evaluación | sin coste de síntesis: la rejilla usa el corpus publicado de 455M (D-EG-26) | [smoke (2026-11-27)](../reports/smoke/fig2_6.md) |
| **Tabla 2.3**: Porcentaje de n-gramas de los documentos sintéticos que coinciden con los del documento fuente | [`tab2_3.sh`](../scripts/reproduce/tab2_3.sh) | 8×H100 (Ap. A.2, L4003) | estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria) + 11 h de instruct (quality_paper entrena EntiGraph Instruct, §2.4.3) y Rephrase CPT ~3,9 h; la tabla solo necesita la síntesis y el análisis, pero `entigraph run` entrena antes | estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4): ~$5.750 (EntiGraph, 455M) + ~$590 (Rephrase, 38M) | [smoke (2026-11-27)](../reports/smoke/tab2_3.md) |
| **Tabla 2.4**: QA en QuALITY con RAG de libro abierto: precisión y Recall@8 | [`tab2_4.sh`](../scripts/reproduce/tab2_4.sh) | 8×H100 (Ap. A.2, L4003); API de OpenAI (embeddings) y Cohere (rerank) | estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria); la evaluación RAG no se estima | sin coste de síntesis (corpus publicado de EntiGraph, D-EG-26); ~4,5M tokens de text-embedding-3-large y ~13.500 búsquedas de rerank-english-v3.0 (K = 128, 3 tamaños de chunk), sin precio en pricing.yaml | [smoke (2026-11-27)](../reports/smoke/tab2_4.md) |
| **Fig. A.1**: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph | [`figA_1.sh`](../scripts/reproduce/figA_1.sh) | solo API (sin GPU) | la memoria no da la duración de la síntesis; no se estima | estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4): ~$5.750 por los 455M tokens (la misma síntesis que la Tabla 2.3) | [smoke (2026-11-27)](../reports/smoke/figA_1.md) |
| **Fig. A.2**: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT | [`figA_2.sh`](../scripts/reproduce/figA_2.sh) | 8×H100 por punto de la rejilla (Ap. A.2); Slurm para la rejilla de EntiGraph | estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h (EntiGraph) + ~5,3 h (Rephrase) + ~4,3 h (QA SFT) de CPT; sin la evaluación | memoria: más de $5K por los 28M tokens de QA SFT con GPT-4-Turbo (Ap. A.3, L4073). Estimación con claude-sonnet-5-5 (D-LLM-4): $0 de síntesis de EntiGraph (corpus publicado, D-EG-26) + ~$590 (Rephrase) + ~$420 (QA SFT; el estimador supone salidas de `max_tokens` y las respuestas de QA son cortas, así que lo subestima) | [smoke (2026-11-27)](../reports/smoke/figA_2.md) |
| **Fig. A.3**: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03) | [`figA_3.sh`](../scripts/reproduce/figA_3.sh) | CPU (los parámetros de la figura: V = 100, p = 0,03, 100.000 pasos) | medido: ~8 s en CPU (12 núcleos lógicos; las dos variantes) | $0 (sin LLM) | [paper (2026-11-27)](../reports/paper/figA_3.md) |

### §3.1 y §4.4: s1 y *budget forcing* (`csia.s1`)

| Resultado | Script | Hardware (paper) | Tiempo (paper) | Coste API (paper) | Estado |
|---|---|---|---|---|---|
| **Tabla 3.1**: s1-32B frente a otros modelos de razonamiento en AIME24, MATH500 y GPQA Diamond | [`tab3_1.sh`](../scripts/reproduce/tab3_1.sh) | 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8) | SFT de s1-32B: 26 min en 16×H100 con FSDP (L1996; 7 H100·h, L5782). Evaluación, estimación: la ejecución compartida con las Fig. 4.4 y 4.5 genera ~38M tokens (10 ajustes × 728 preguntas × 2 modelos con las longitudes de las Fig. 4.4/4.5, más 8,2M del voto mayoritario de la Fig. 4.5b); a 2·N FLOPs por token (N = 32,5B) al 40 % de MFU en 8×H100 bf16, ≈ 13 min. Es una cota inferior: la memoria evalúa en float32 (App. C.3, L7189) | ≈ $1,6, estimación. El pool publicado de 59K ya trae trazas, notas y dominios (D-S1-14, D-S1-22), así que solo se paga el extractor gpt-4o-mini del voto mayoritario (D-S1-15): ≤ 198 × 64 = 12.672 llamadas de ~1.250 tokens. gpt-4o-mini no tiene precio verificado: con claude-haiku-5-5 en su lugar, ≈ $1,6 ($8 si cada respuesta agotara max_tokens = 1.024). Regenerar notas y dominios como la memoria (Claude 3.5 Sonnet, sin precio verificado) costaría ≈ $2.600 con claude-sonnet-5-5 en su lugar | [smoke (2026-11-27)](../reports/smoke/tab3_1.md) |
| **Fig. 4.4**: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing | [`fig4_4.sh`](../scripts/reproduce/fig4_4.sh) | 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8) | la ejecución de la Tabla 3.1 (paper): SFT de 26 min en 16×H100 (L1996) y evaluación estimada en ≈ 13 min en 8×H100 bf16 (~38M tokens a 2·N FLOPs por token al 40 % de MFU; cota inferior, float32 en la memoria) | ≈ $1,6, estimación: la de la Tabla 3.1, que comparte la ejecución (extractor del voto mayoritario con claude-haiku-5-5 en lugar de gpt-4o-mini) | [smoke (2026-11-27)](../reports/smoke/fig4_4.md) |
| **Fig. 4.5**: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario) | [`fig4_5.sh`](../scripts/reproduce/fig4_5.sh) | 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8) | la ejecución de la Tabla 3.1 (paper): SFT de 26 min en 16×H100 (L1996) y evaluación estimada en ≈ 13 min en 8×H100 bf16, de los que el voto mayoritario (8,2M tokens, Fig. 4.5b) es ~3 min (cota inferior, float32 en la memoria) | ≈ $1,6, estimación: extractor gpt-4o-mini (D-S1-15) sobre ≤ 12.672 muestras de GPQA sin letra extraíble por reglas; con claude-haiku-5-5 en su lugar, porque gpt-4o-mini no tiene precio verificado ($8 de cota si cada respuesta agotara max_tokens) | [smoke (2026-11-27)](../reports/smoke/fig4_5.md) |
| **Tabla B.11**: Ablaciones de datos de s1K: 1K-random, 1K-diverse, 1K-longest y 59K-full frente a s1K | [`tabB_11.sh`](../scripts/reproduce/tabB_11.sh) | 16×H100 para los SFT (59K-full: 394 H100·h, L5782); 8×H100 con vLLM para la evaluación | SFT: 4 × 7 H100·h para s1K y las tres selecciones de 1K (L5782, mismos hiperparámetros, L5989) + 394 H100·h para 59K-full (L5782) ≈ 422 H100·h (~26 h en 16×H100). Evaluación sin forzar, estimación: 5 modelos × 728 preguntas ≈ 13M tokens (longitudes de la Fig. 4.4) a 2·N FLOPs por token al 40 % de MFU en 8×H100 bf16 ≈ 5 min, cota inferior (float32 en la memoria, App. C.3) | ≈ $0 con el pool publicado de 59K, que trae trazas, notas y dominios (D-S1-14, D-S1-22), y sin voto mayoritario. Regenerar notas y dominios como la memoria (Claude 3.5 Sonnet, sin precio verificado) costaría ≈ $2.600 con claude-sonnet-5-5 en su lugar | [smoke (2026-11-27)](../reports/smoke/tabB_11.md) |

### §3.2–3.6: SBP (`csia.sbp`)

| Resultado | Script | Hardware (paper) | Tiempo (paper) | Coste API (paper) | Estado |
|---|---|---|---|---|---|
| **Fig. 3.3**: Dinámica de entrenamiento a escala 200B | [`fig3_3.sh`](../scripts/reproduce/fig3_3.sh) | TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 | memoria: 3 × 11K h de TPU v5p (baseline, oráculo y SBP; L2366-2367) + 2,5K h de B200 de síntesis (L4982) + la búsqueda de vecinos («155M CPU hours», L4902, tal como está impreso); el synthesizer-tuning y la evaluación de las instantáneas no se citan | estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; juez de la memoria sin nombre, se usa claude-opus-5-5; 60 tokens de salida o el tope de 256) | [smoke (2026-11-27)](../reports/smoke/fig3_3.md) |
| **Tabla 3.2**: Comparación con cómputo igualado: SBP y oráculo frente a la línea base de repetición | [`tab3_2.sh`](../scripts/reproduce/tab3_2.sh) | TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 | memoria: 3 brazos por escala a 11K / 59K / 265K h de TPU v5p cada uno (L2366-2367), en total ~1,0M h de TPU v5p; síntesis 2,5K + 4,2K + 8,4K h de B200 (L4982-4983); búsqueda de vecinos «155M CPU hours» para 60M documentos (L4902, tal como está impreso; parece una errata, D-SBP-11) | estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador y escala (200 muestras × 3 jueces; juez de la memoria sin nombre, se usa claude-opus-5-5) | [smoke (2026-11-27)](../reports/smoke/tab3_2.md) |
| **Tabla 3.3**: Calidad de los documentos sintetizados a escala 200B y 1T | [`tab3_3.sh`](../scripts/reproduce/tab3_3.sh) | TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 | memoria: lo mismo que la Tabla 3.2 (~1,0M h de TPU v5p, 15,1K h de B200; L2366-2367 y L4982-4983), con la que comparte ejecuciones; los jueces no tienen tiempo citado | estimación: ~$138–232 de jueces de calidad por escala (1.000 + 1.000 × 2 + 10.000 sintéticos y 1.000 + 10.000 reales; §3.5.2) y ~$4,7–7,0 de mideval por instantánea; en total ~$430–720 para las tres escalas; juez de la memoria sin nombre, se usa claude-opus-5-5 (60 tokens de salida o el tope de 256) | [smoke (2026-11-27)](../reports/smoke/tab3_3.md) |
| **Fig. B.2**: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo | [`figB_2.sh`](../scripts/reproduce/figB_2.sh) | TPU v5p, B200 y CPU, como la Tabla 3.2 a escala 200B; §3.4.2 y Ap. B.1.1 | memoria: la ejecución de 200B (3 × 11K h de TPU v5p, L2366-2367; 2,5K h de B200, L4982; búsqueda de vecinos «155M CPU hours», L4902) más un synthesizer-tuning sobre pares aleatorios (Tabla B.1), sin tiempo citado | estimación: ~$250–360 del juez por intervalo (14 × 1.000 pares × 2 jueces) + ~$138–232 de la Tabla 3.3 + ~$4,7–7,0 de mideval por instantánea; juez de la memoria sin nombre, se usa claude-opus-5-5 | [smoke (2026-11-27)](../reports/smoke/figB_2.md) |
| **Fig. B.3**: Rendimiento de SBP frente a los tokens sintéticos a escala 200B | [`figB_3.sh`](../scripts/reproduce/figB_3.sh) | TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 | memoria: 8 preentrenamientos de 11K h de TPU v5p (3 de la ejecución principal, compartida con la Tabla 3.2, y 5 de la de mezcla; L2366-2367) + 2,5K h de B200 de síntesis (L4982) y, estimado con el rendimiento citado de 8,3K tokens/s (L4981), ~3,3K h de B200 para los 100B de la mezcla | estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador y ejecución (200 muestras × 3 jueces; claude-opus-5-5) | [smoke (2026-11-27)](../reports/smoke/figB_3.md) |
| **Fig. B.4**: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (3B) | [`figB_4.sh`](../scripts/reproduce/figB_4.sh) | TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 | memoria: 4 preentrenamientos de 59K h de TPU v5p (L2366-2367) y, estimado con el rendimiento citado de 8,3K tokens/s por B200 (L4981), ~8,4K h de B200 para sintetizar 250B (la memoria da 4,2K h para 125B, L4983); búsqueda de vecinos «155M CPU hours» (L4902, tal como está impreso) | estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; claude-opus-5-5) | [smoke (2026-11-27)](../reports/smoke/figB_4.md) |
| **Fig. B.5**: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B) | [`figB_5.sh`](../scripts/reproduce/figB_5.sh) | TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 | memoria: 4 preentrenamientos de 265K h de TPU v5p (L2366-2367) + 8,4K h de B200 de síntesis (L4983); búsqueda de vecinos «155M CPU hours» (L4902, tal como está impreso) | estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; claude-opus-5-5) | [smoke (2026-11-27)](../reports/smoke/figB_5.md) |
| **Tabla B.1**: Similitud de embeddings de pares emparejados, aleatorios y generados (SBP y aleatorio) | [`tabB_1.sh`](../scripts/reproduce/tabB_1.sh) | TPU v5p, B200 y CPU, como la Tabla 3.2 a escala 200B; §3.4.2 y Ap. B.1.1 | memoria: la ejecución de 200B (3 × 11K h de TPU v5p, L2366-2367; 2,5K h de B200, L4982) más un synthesizer-tuning de 3B sobre pares aleatorios y 1.000 generaciones, sin tiempo citado | estimación: la de la Fig. B.2 en paper, con la que comparte comando (la ablación no usa API) | [smoke (2026-11-27)](../reports/smoke/tabB_1.md) |

### Capítulo 4: investigador automático (`csia.researcher`)

| Resultado | Script | Hardware (paper) | Tiempo (paper) | Coste API (paper) | Estado |
|---|---|---|---|---|---|
| **Fig. 4.3**: Best-of-N (N = 50) por modelo: autoejecución y ejecución con GPT-5 | [`fig4_3.sh`](../scripts/reproduce/fig4_3.sh) | GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); Docker con GPU, imágenes csia-env-{grpo,nanogpt} y datos preparados en CSIA_ENV_DATA | estimación (cota superior, D-REP-2): ejecuciones × presupuesto × GPU. GRPO: 7 ideadores × 50 ideas × 2 h (D-RES-6, D-RES-23) × 1 GPU = 700 GPU·h; nanoGPT: (6 × 50 + 240) ideas × 25 min (L2963–2964) × 8 H100 = 1.800 GPU·h; total ≈ 2.500 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT) | estimación (--dry-run, cota superior: cada muestra de diff revisada dos veces): ~290 M tokens de entrada y ~429 M de salida, ≈ $9.182 sin la línea del juez que añade el --dry-run. Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios. Qwen3-235B-A22B en vLLM local no tendría coste de API | [smoke (2026-11-27)](../reports/smoke/fig4_3.md) |
| **Fig. 4.6**: Mejor rendimiento en cada época de la búsqueda guiada por ejecución | [`fig4_6.sh`](../scripts/reproduce/fig4_6.sh) | GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); Docker con GPU y datos preparados en CSIA_ENV_DATA | estimación (cota superior, D-REP-2): ejecuciones × presupuesto × GPU. GRPO: 3 modelos × 500 ideas × 2 h (D-RES-6, D-RES-23) × 1 GPU = 3.000 GPU·h; nanoGPT: 3 × 800 × 25 min (L2963–2964) × 8 H100 = 8.000 GPU·h; total ≈ 11.000 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT). Reloj por modelo con el paralelismo de las configs (8 GPU en GRPO, un nodo en nanoGPT): ≈ 125 h y ≈ 333 h; con todas las ideas de una época en paralelo, ≥ 10 × 2 h = 20 h y ≥ 10 × 25 min ≈ 4,2 h | estimación (--dry-run, cota superior: cada muestra de diff revisada dos veces): ~1.290 M tokens de entrada y ~1.879 M de salida, ≈ $35.619 sin la línea del juez: por búsqueda, $8.583 (nanoGPT) y $5.665 (GRPO) con Opus o GPT-5, $4.291 y $2.832 con Sonnet. Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios | [smoke (2026-11-27)](../reports/smoke/fig4_6.md) |
| **Fig. 4.7**: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo | [`fig4_7.sh`](../scripts/reproduce/fig4_7.sh) | 8×H100 por idea (L2957, L7130–7132); Docker con GPU y datos de nanoGPT en CSIA_ENV_DATA | estimación (cota superior, D-REP-2): la búsqueda de nanoGPT con GPT-5 (800 ejecuciones × 25 min × 8 H100 ≈ 2.667 GPU·h, compartida con la Fig. 4.6) y el pool de 240 ideas (≈ 800 GPU·h, compartido con la Fig. 4.3); lo que usa la figura son 240 + 240 ejecuciones, ≈ 1.600 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT) | estimación (--dry-run, cota superior): $8.583 de la búsqueda y $2.569 del pool (≈ $11.151, todo compartido con las Fig. 4.6 y 4.3), con claude-opus-5-5 ($4/$20 por Mtok, pricing.yaml 2026-11-03) en lugar de GPT-5, que no tiene precio verificado (D-LLM-4) | [smoke (2026-11-27)](../reports/smoke/fig4_7.md) |
| **Tabla 4.1**: Resultados principales: línea base, búsqueda guiada por ejecución y mejor experto humano | [`tab4_1.sh`](../scripts/reproduce/tab4_1.sh) | GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); el tiempo hasta 3,28 se mide en 8×H100 (L3354–3357) | estimación (cota superior, D-REP-2): las seis búsquedas de la Fig. 4.6, ≈ 11.000 GPU·h; las dos líneas base, 2 h × 1 GPU (GRPO) + 25 min × 8 H100 (nanoGPT) ≈ 5,3 GPU·h; y el tiempo hasta 3,28 de la mejor solución y de la línea base: ≤ 2 × 60 min de entrenamiento sin tope (N-7) × 8 H100 = 16 GPU·h, más la evaluación por bisección | estimación (--dry-run, cota superior): ≈ $35.619 de las búsquedas, compartidos con la Fig. 4.6 (mismas sustituciones de precio); el tiempo hasta 3,28 no usa LLM | [smoke (2026-11-27)](../reports/smoke/tab4_1.md) |
| **Tabla 4.2**: Ideas de ajuste de hiperparámetros frente a ideas algorítmicas en toda la búsqueda | [`tab4_2.sh`](../scripts/reproduce/tab4_2.sh) | las seis búsquedas de la Fig. 4.6 (GPU) y el juez (API, sin GPU) | estimación: las seis búsquedas de la Fig. 4.6 (≈ 11.000 GPU·h, compartidas) y 3.900 llamadas del juez a la API, sin GPU | estimación (--dry-run de analyze): juez ≈ $148,67 sobre las 3.900 ideas previstas (~42 M tokens de entrada), más ≈ $35.619 de las búsquedas, compartidos con la Fig. 4.6. El juez es el ideador de cada búsqueda (D-RES-21): Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios. En GRPO y en nanoGPT con GPT-5 el directorio también guarda el best-of-N de la Fig. 4.3, que analyze clasifica aparte (≤ $9 más) | [smoke (2026-11-27)](../reports/smoke/tab4_2.md) |
| **Fig. C.1**: RL desde la recompensa de ejecución: recompensa media y máxima por época | [`figC_1.sh`](../scripts/reproduce/figC_1.sh) | Qwen3-30B-A3B entrenado con Tinker (L7116, L7150–7151) y 256 GPU (GRPO) o 1.024 GPU (nanoGPT) en paralelo para las recompensas de cada lote (L7130–7134) | estimación (cota superior, D-REP-2): GRPO 40 épocas × 256 rollouts × 2 h × 1 GPU = 20.480 GPU·h; nanoGPT 68 × 128 × 25 min × 8 H100 ≈ 29.013 GPU·h; total ≈ 49.500 GPU·h (épocas de la Fig. C.1, grupos de L7128–7134). Con las 256 y 1.024 GPU en paralelo de la memoria, cada época dura al menos una ejecución: ≥ 80 h (GRPO) y ≥ 28 h (nanoGPT) de reloj, más el muestreo, la implementación, la evaluación y la actualización de la política | estimación (--dry-run, cota superior): ejecutor ≈ $208.163 (GRPO $115.319 por 10.240 ejecuciones; nanoGPT $92.844 por 8.704) con claude-opus-5-5 ($4/$20 por Mtok), el ejecutor por defecto de las configs, porque la memoria no dice cuál usa el RL (D-RES-13). Tinker (entrenamiento y muestreo de Qwen3-30B-A3B) no se valora | [smoke (2026-11-27)](../reports/smoke/figC_1.md) |

### Detalle por resultado

#### Fig. 2.2: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M)

Fuente: Fig. 2.2 (L1396), §2.4.2.

Curvas medidas: EntiGraph CPT y Rephrase CPT (`entigraph scale`: un CPT por tamaño de submuestra) y las rectas de Raw CPT y del modelo base (`raw_*`). Referencias de la memoria: Llama 3 8B Base (39,49 %), Raw CPT (38,15 %), GPT-3.5 y GPT-4 de libro cerrado (44,81 % y 51,30 %) y EntiGraph CPT con 455M tokens (56,22 %). La curva de Rephrase CPT de la memoria no tiene valores en el texto y no se dibuja; GPT-3.5 y GPT-4 no se evalúan (el módulo solo evalúa modelos locales).

- **smoke**: CPU · medido: ~43 min en CPU (12 núcleos lógicos, compartida con otros trabajos): rejilla de EntiGraph de 7 puntos ~27 min, de Rephrase ~9 min y Raw CPT ~7 min · coste: $0 (MockLLM)
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/raw_smoke.yaml`
- **dev**: 1 GPU; Llama 3.1 8B Instruct servido con vLLM como generador (quality_dev.yaml) · estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU; N = 0,5B de Qwen2.5-0.5B; D ≈ 34M tokens de las dos rejillas y Raw CPT, según `entigraph scale --dry-run`); la síntesis con vLLM y la evaluación no se estiman · coste: $0 (generador local, sin API)
  - `csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,2000000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/raw_dev.yaml`
- **paper**: 8×H100 por punto de la rejilla (Ap. A.2, L4003); scale_paper.yaml reparte la rejilla con Slurm · estimación a 6090 tok/s (Ap. A.2, L4003–4007): rejilla de EntiGraph ~91 h (1,99B tokens de CPT; el punto de 455M ~46 h con el 10 % de replay, 41 h según la memoria sin contarlo), rejilla de Rephrase ~5,3 h y Raw CPT 0,3 h; sin la evaluación · coste: la rejilla de EntiGraph usa el corpus publicado de 455M (D-EG-26): sin coste de síntesis (generarlo de nuevo con quality_paper.yaml: ~$5.750 con claude-sonnet-5-5 en lugar de gpt-4-turbo, D-LLM-4); ~$590 por los 38M de Rephrase con claude-sonnet-5-5; Raw CPT no usa LLM. La rejilla de Rephrase ([0,3; 1; 3; 10; 38] M) es nuestra: la memoria solo dice que se paró en 38M tokens (L1367).
  - `csia entigraph scale -c configs/entigraph/scale_paper.yaml`
  - `csia entigraph scale -c configs/entigraph/rephrase_paper.yaml --set scale.grid_tokens=[300000,1000000,3000000,10000000,38000000] --set eval.models=[cpt] --set instruct.enabled=false`
  - `csia entigraph run -c configs/entigraph/raw_paper.yaml`

#### Fig. 2.3: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano

Fuente: Fig. 2.3 (L1473), §2.4.3 y Ap. A.7.2.

Resumidores medidos: EntiGraph Instruct (`summarization_*`) y Raw Instruct (la misma config con `synth.method=raw` y 4 épocas, Ap. A.2, L3992). Referencias: los puntos de EntiGraph corto y largo, leídos de la figura (aproximados), y el resumen humano (1, 1) por definición. Los puntos de GPT-3.5, GPT-4 y Raw Instruct de la figura no están transcritos, y el módulo no resume con modelos de API.

- **smoke**: CPU · medido: ~1,6 min en CPU (12 núcleos lógicos, compartida con otros trabajos): ~46 s EntiGraph Instruct y ~52 s Raw Instruct · coste: $0 (MockLLM, también el juez). El resumen «humano» es el primer párrafo de cada artículo (`human: fixture`): los cocientes solo prueban la cadena.
  - `csia entigraph run -c configs/entigraph/summarization_smoke.yaml`
  - `csia entigraph run -c configs/entigraph/summarization_smoke.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw`
- **dev**: 1 GPU; generador Llama 3.1 8B Instruct con vLLM; juez por la API de Anthropic · estimación: < 1 h de CPT e instruct en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B); el juez y la síntesis no se estiman · coste: estimación del juez claude-opus-5-5 (summarization_dev.yaml): ≤ ~$33 por resumidor si los 75 artículos con resumen de sQuALITY entran (675 peticiones, ~3,2M + ~1,0M tokens; con `max_articles: 50` serán menos); tope de $50 por ejecución (`cost.budget_usd`)
  - `csia entigraph run -c configs/entigraph/summarization_dev.yaml`
  - `csia entigraph run -c configs/entigraph/summarization_dev.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw`
- **paper**: 8×H100 (Ap. A.2, L4003) · estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria) + 11 h de instruct (250M tokens, L3996) y Raw CPT 0,3 h + 11 h de instruct; sin la evaluación · coste: sin coste de síntesis (corpus publicado de EntiGraph, D-EG-26); ~$16 por resumidor para el juez GPT-4 (Ap. A.7.2; 675 peticiones con 75 artículos), estimado con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4). summarization_paper.yaml entrena sobre el corpus publicado de EntiGraph (D-EG-26). Su CPT se repite aunque quality_paper.yaml ya lo haya entrenado: el pipeline no comparte modelos entre configs.
  - `csia entigraph run -c configs/entigraph/summarization_paper.yaml`
  - `csia entigraph run -c configs/entigraph/summarization_paper.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw`

#### Fig. 2.4: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct

Fuente: Fig. 2.4 (L1555), §2.5.1.

El generador se elige con `llm.*` en la config: GPT-4-Turbo en `*_paper` y Llama 3.1 8B Instruct servido con vLLM en `*_dev` (o con `--set llm.…` sobre `*_paper`). Cada brazo es un `entigraph scale` con su propio `run.name`, porque los puntos de la rejilla se guardan en `<run.name>/scale-<n>` y dos brazos con el mismo nombre se pisarían. Referencias: Llama 3 8B Base (39,49 %), GPT-4 de libro cerrado (51,30 %) y EntiGraph con GPT-4-Turbo y 455M tokens (56,22 %); la memoria no da cifras de las curvas con Llama 3.1.

- **smoke**: CPU · medido: ~37 min en CPU (12 núcleos lógicos, compartida con otros trabajos): las rejillas de EntiGraph (~27 min) y Rephrase (~9 min) de la Fig. 2.2, que se reutilizan · coste: $0 (MockLLM). En smoke los dos brazos usan MockLLM, que no depende del modelo: la comparación entre generadores no tiene sentido a esta escala y solo se comprueba la cadena EntiGraph frente a Rephrase.
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
- **dev**: 1 GPU; Llama 3.1 8B Instruct servido con vLLM (el generador débil de §2.5.1) · estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 33M tokens); la síntesis con vLLM no se estima · coste: $0 (generador local, sin API). Solo los brazos con Llama 3.1 8B Instruct: el de GPT-4-Turbo es de pago y sin precio verificado, y la escala dev no lo incluye.
  - `csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,2000000] --set eval.models=[cpt]`
- **paper**: 8×H100 por punto de la rejilla (Ap. A.2); vLLM con Llama 3.1 8B Instruct para los brazos débiles · estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h (EntiGraph con GPT-4-Turbo) + ~79 h (EntiGraph con Llama 3.1, 334M tokens, L1526) + ~5,3 h (Rephrase con Llama 3.1) de CPT; la generación con vLLM y la evaluación no se estiman · coste: el brazo de GPT-4-Turbo usa el corpus publicado, generado con GPT-4-Turbo (D-EG-26): sin coste de síntesis; los brazos con Llama 3.1 8B Instruct no usan API (exigen `--yes`: un modelo local no tiene precio). La rejilla y el presupuesto de Rephrase con Llama 3.1 (38M) son nuestros: la memoria no los da.
  - `csia entigraph scale -c configs/entigraph/scale_paper.yaml`
  - `csia entigraph scale -c configs/entigraph/scale_paper.yaml --set llm.backend=openai_compatible --set llm.base_url=http://localhost:8000/v1 --set llm.model=meta-llama/Llama-3.1-8B-Instruct --set llm.api_key_env=null --set cost.budget_usd=null --set cost.budget_tokens=1000000000 --set synth.method=entigraph --set synth.entigraph.total_tokens=334000000 --set scale.grid_tokens=[100000,300000,1000000,3000000,10000000,30000000,100000000,300000000,334000000] --set run.name=entigraph_scale_llama31`
  - `csia entigraph scale -c configs/entigraph/rephrase_paper.yaml --set llm.backend=openai_compatible --set llm.base_url=http://localhost:8000/v1 --set llm.model=meta-llama/Llama-3.1-8B-Instruct --set llm.api_key_env=null --set cost.budget_usd=null --set cost.budget_tokens=1000000000 --set scale.grid_tokens=[300000,1000000,3000000,10000000,38000000] --set eval.models=[cpt] --set instruct.enabled=false --set run.name=entigraph_rephrase_llama31`

#### Fig. 2.5: Escalado de EntiGraph CPT en Coursera Exam QA

Fuente: Fig. 2.5 (L1667), §2.5.3.

Curva de EntiGraph CPT (`entigraph scale` sobre `coursera_*`) y un punto de Rephrase. La memoria solo dibuja los puntos con menos del 5 % de errores de formato (L1644–1650): el extractor los separa de los demás. Referencias: Llama 3 8B Base (48,26 %) y EntiGraph CPT con 32M tokens (53,87 %).

- **smoke**: CPU · medido: ~11 min en CPU (12 núcleos lógicos, compartida con otros trabajos): rejilla de EntiGraph ~7,4 min y Rephrase ~3,9 min · coste: $0 (MockLLM). El corpus de prueba sustituye a las transcripciones (smoke no descarga nada); se ejercita la evaluación con varias respuestas correctas.
  - `csia entigraph scale -c configs/entigraph/coursera_smoke.yaml --set scale.grid_tokens=[2000,6000,12000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/coursera_smoke.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=2000 --set eval.models=[cpt] --set run.name=entigraph_coursera_rephrase`
- **dev**: 1 GPU; Llama 3.1 8B Instruct servido con vLLM; descarga Coursera de GitHub (D-EG-11) · estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 25M tokens); la síntesis con vLLM no se estima · coste: $0 (generador local, sin API)
  - `csia entigraph scale -c configs/entigraph/coursera_dev.yaml --set scale.grid_tokens=[300000,1000000,3000000,5000000] --set eval.models=[cpt]`
  - `csia entigraph run -c configs/entigraph/coursera_dev.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=2000000 --set eval.models=[cpt] --set run.name=entigraph_coursera_rephrase`
- **paper**: 8×H100 (Ap. A.2, L4003) · estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~6,4 h de CPT para la rejilla de EntiGraph y ~2,2 h para Rephrase; sin la evaluación · coste: estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4), con 15 transcripciones de 124K tokens en total (L1638): ~$455 por los 32M tokens de EntiGraph y ~$400 por los 22M de Rephrase (L1648). La rejilla ([1; 2; 4; 8; 16; 32] M) es nuestra; la memoria empieza la curva donde el error de formato baja del 5 % y llega a 32M (L1672).
  - `csia entigraph scale -c configs/entigraph/coursera_paper.yaml --set scale.grid_tokens=[1000000,2000000,4000000,8000000,16000000,32000000] --set eval.models=[cpt] --set instruct.enabled=false`
  - `csia entigraph run -c configs/entigraph/coursera_paper.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=22000000 --set eval.models=[cpt] --set instruct.enabled=false --set run.name=entigraph_coursera_rephrase`

#### Fig. 2.6: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT

Fuente: Fig. 2.6 (L1829), §2.7.3 y Ap. A.5.1.

`entigraph scale` ajusta y = a − Σ b_i·r_i^x con tres términos (Ap. A.5.1, L4499–4504) cuando hay al menos 7 puntos completos; x son millones de tokens sintéticos (el tamaño de la rejilla). La curva de referencia es el ajuste publicado (L4507), no datos de la figura.

- **smoke**: CPU · medido: ~27 min en CPU (12 núcleos lógicos, compartida con otros trabajos): la rejilla de 7 puntos de la Fig. 2.2, que se reutiliza · coste: $0 (MockLLM)
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
- **dev**: 1 GPU; Llama 3.1 8B Instruct servido con vLLM (quality_dev.yaml) · estimación: < 10 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 26M tokens); la síntesis con vLLM no se estima · coste: $0 (generador local, sin API)
  - `csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]`
- **paper**: 8×H100 por punto de la rejilla (Ap. A.2); Slurm (scale_paper.yaml) · estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h de CPT para los 9 puntos (1,99B tokens); sin la evaluación · coste: sin coste de síntesis: la rejilla usa el corpus publicado de 455M (D-EG-26)
  - `csia entigraph scale -c configs/entigraph/scale_paper.yaml`

#### Tabla 2.3: Porcentaje de n-gramas de los documentos sintéticos que coinciden con los del documento fuente

Fuente: Tabla 2.3 (L1613), §2.5.2.

Etapa `analysis` de `entigraph run` (`analysis.lexical`), sobre 100 artículos como en L1600. La memoria tokeniza con Llama 3.1 (L1600–1601); cada escala usa el tokenizador de su config (BPE propio en smoke, Qwen2.5 en dev, Llama 3 8B en paper).

- **smoke**: CPU · medido: ~11 min en CPU (12 núcleos lógicos, compartida con otros trabajos): ~4,3 min EntiGraph y ~6,4 min Rephrase · coste: $0 (MockLLM). MockLLM compone su texto con frases del artículo, así que el solapamiento es mucho mayor que en la memoria: no es comparable.
  - `csia entigraph run -c configs/entigraph/quality_smoke.yaml`
  - `csia entigraph run -c configs/entigraph/rephrase_smoke.yaml`
- **dev**: 1 GPU; Llama 3.1 8B Instruct servido con vLLM · estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B); la síntesis con vLLM y la evaluación no se estiman · coste: $0 (generador local, sin API)
  - `csia entigraph run -c configs/entigraph/quality_dev.yaml`
  - `csia entigraph run -c configs/entigraph/rephrase_dev.yaml`
- **paper**: 8×H100 (Ap. A.2, L4003) · estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria) + 11 h de instruct (quality_paper entrena EntiGraph Instruct, §2.4.3) y Rephrase CPT ~3,9 h; la tabla solo necesita la síntesis y el análisis, pero `entigraph run` entrena antes · coste: estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4): ~$5.750 (EntiGraph, 455M) + ~$590 (Rephrase, 38M)
  - `csia entigraph run -c configs/entigraph/quality_paper.yaml`
  - `csia entigraph run -c configs/entigraph/rephrase_paper.yaml`

#### Tabla 2.4: QA en QuALITY con RAG de libro abierto: precisión y Recall@8

Fuente: Tabla 2.4 (L1682), §2.6 y Ap. A.4.

Etapa `eval_rag` (`rag_*`): rejilla de chunk_size × top-k × orden × temperatura elegida en validación y precisión en test. Las filas de GPT-4 y GPT-3.5 con *oracle RAG* son solo referencia: el módulo no evalúa modelos de API; su *oracle* con los modelos locales se da aparte.

- **smoke**: CPU · medido: ~5,5 min en CPU (12 núcleos lógicos, compartida con otros trabajos) · coste: $0 (embedder de hashing y reranker léxico)
  - `csia entigraph run -c configs/entigraph/rag_smoke.yaml`
- **dev**: 1 GPU; embedder y reranker locales (extra [rag]); Llama 3.1 8B Instruct con vLLM · estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B); la síntesis y la evaluación no se estiman · coste: $0 (modelos locales)
  - `csia entigraph run -c configs/entigraph/rag_dev.yaml`
- **paper**: 8×H100 (Ap. A.2, L4003); API de OpenAI (embeddings) y Cohere (rerank) · estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria); la evaluación RAG no se estima · coste: sin coste de síntesis (corpus publicado de EntiGraph, D-EG-26); ~4,5M tokens de text-embedding-3-large y ~13.500 búsquedas de rerank-english-v3.0 (K = 128, 3 tamaños de chunk), sin precio en pricing.yaml
  - `csia entigraph run -c configs/entigraph/rag_paper.yaml`

#### Fig. 3.3: Dinámica de entrenamiento a escala 200B

Fuente: Fig. 3.3 (L2450), §3.5.1.

Pérdida (nats/token) de las instantáneas de cada brazo frente a los tokens vistos. El eje x se da en % del presupuesto (200B en la memoria) para que las escalas sean comparables; los puntos de la memoria salen de la geometría vectorial del PDF y caen en los pasos 2.000, 3.000, 4.000, 5.000, 9.000 y 21.000 (× 8,39M tokens). La memoria mide OpenWebText2; el pipeline traza OpenWebText2 cuando hay copia local (`eval.owt2_path`, escala paper) y, si no, el heldout del pool (D-SBP-14).

- **smoke**: CPU · medido: ~2,3 min en CPU sin otra carga (12 núcleos lógicos; suma de las etapas hasta eval, ~1,5 min de síntesis); ~9 min con la CPU compartida · coste: $0 (MockLLM)
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
- **dev**: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2) · estimación: ~3 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 3 brazos × 1B tokens) más la síntesis de 375M tokens, para la que no hay rendimiento citado con este modelo (con el de la memoria, 8,3K tokens/s por B200 con 3B, L4981, ~12,5 h como cota superior) · coste: estimación: ~$1,2–1,8 de mideval por instantánea del sintetizador (50 muestras × 3 jueces; claude-opus-5-5)
  - `csia sbp eval -c configs/sbp/scale200b_dev.yaml`
- **paper**: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 · memoria: 3 × 11K h de TPU v5p (baseline, oráculo y SBP; L2366-2367) + 2,5K h de B200 de síntesis (L4982) + la búsqueda de vecinos («155M CPU hours», L4902, tal como está impreso); el synthesizer-tuning y la evaluación de las instantáneas no se citan · coste: estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; juez de la memoria sin nombre, se usa claude-opus-5-5; 60 tokens de salida o el tope de 256)
  - `csia sbp eval -c configs/sbp/scale200b_paper.yaml`

#### Tabla 3.1: s1-32B frente a otros modelos de razonamiento en AIME24, MATH500 y GPQA Diamond

Fuente: Tabla 3.1 (L1998), §3.1.

Solo se miden s1-32B (SFT de Qwen2.5-32B-Instruct con s1K, sin budget forcing) y su modelo base; las demás filas son de los informes respectivos (L1999–L2000) y figuran solo como referencia. Las cifras de s1-32B de la memoria no son coherentes entre sí (DECISIONS D-S1-10): se compara con la Tabla 3.1.

- **smoke**: CPU · medido: ~1,4 min en CPU (12 núcleos lógicos) desde cero, con 15 épocas de SFT (D-S1-24) · coste: $0 (MockLLM). Benchmark sintético con ítems de formato AIME24 y GPQA Diamond: la fila MATH500 queda «no medido».
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- **dev**: 1 GPU (Qwen2.5-1.5B-Instruct, vLLM en float32); acceso a Hugging Face (D-ENV-2) · estimación: SFT ≈ 10 min (6·N·D con N = 1,5B y D = 4,7M tokens de s1K, Tabla B.12 L5822, × 5 épocas) y evaluación ≤ 8 min (2·N FLOPs por token, ≤ 56M tokens con el tope de pensamiento de 12.000 de s1k_dev.yaml), en 1×H100 bf16 al 40 % de MFU · coste: $0 (s1K publicado: sin LLM de pago)
  - `csia s1 run -c configs/s1/s1k_dev.yaml`
- **paper**: 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8) · SFT de s1-32B: 26 min en 16×H100 con FSDP (L1996; 7 H100·h, L5782). Evaluación, estimación: la ejecución compartida con las Fig. 4.4 y 4.5 genera ~38M tokens (10 ajustes × 728 preguntas × 2 modelos con las longitudes de las Fig. 4.4/4.5, más 8,2M del voto mayoritario de la Fig. 4.5b); a 2·N FLOPs por token (N = 32,5B) al 40 % de MFU en 8×H100 bf16, ≈ 13 min. Es una cota inferior: la memoria evalúa en float32 (App. C.3, L7189) · coste: ≈ $1,6, estimación. El pool publicado de 59K ya trae trazas, notas y dominios (D-S1-14, D-S1-22), así que solo se paga el extractor gpt-4o-mini del voto mayoritario (D-S1-15): ≤ 198 × 64 = 12.672 llamadas de ~1.250 tokens. gpt-4o-mini no tiene precio verificado: con claude-haiku-5-5 en su lugar, ≈ $1,6 ($8 si cada respuesta agotara max_tokens = 1.024). Regenerar notas y dominios como la memoria (Claude 3.5 Sonnet, sin precio verificado) costaría ≈ $2.600 con claude-sonnet-5-5 en su lugar. La tabla solo usa el ajuste «no-forcing», pero la ejecución es la de las Fig. 4.4 y 4.5 (malla completa de budget forcing y voto mayoritario).
  - `csia s1 run -c configs/s1/s1k_paper.yaml`

#### Tabla 3.2: Comparación con cómputo igualado: SBP y oráculo frente a la línea base de repetición

Fuente: Tabla 3.2 (L2386), §3.5.1.

Línea base, Δ SBP y Δ oráculo de cada escala, y el % del Δ de exactitud QA media del oráculo que capta SBP (L2412, L2452, L2454). Las perplejidades no tienen normalización conocida (D-SBP-7): compara los Δ, no los valores absolutos. En smoke y dev se miden sustitutos (heldout del pool, MMLU sintético y opción múltiple sintética) en tabla aparte; los valores de la memoria se muestran para las tres escalas.

- **smoke**: CPU · medido: ~2,3 min en CPU sin otra carga (12 núcleos lógicos; suma de las etapas hasta eval, ~1,5 min de síntesis); ~9 min con la CPU compartida · coste: $0 (MockLLM)
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
- **dev**: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2) · estimación: ~3 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 3 brazos × 1B tokens) más la síntesis de 375M tokens (sin rendimiento citado para este modelo; ~12,5 h como cota superior con el de la memoria, L4981) · coste: estimación: ~$1,2–1,8 de mideval por instantánea del sintetizador (50 muestras × 3 jueces; claude-opus-5-5)
  - `csia sbp eval -c configs/sbp/scale200b_dev.yaml`
- **paper**: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 · memoria: 3 brazos por escala a 11K / 59K / 265K h de TPU v5p cada uno (L2366-2367), en total ~1,0M h de TPU v5p; síntesis 2,5K + 4,2K + 8,4K h de B200 (L4982-4983); búsqueda de vecinos «155M CPU hours» para 60M documentos (L4902, tal como está impreso; parece una errata, D-SBP-11) · coste: estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador y escala (200 muestras × 3 jueces; juez de la memoria sin nombre, se usa claude-opus-5-5)
  - `csia sbp eval -c configs/sbp/scale200b_paper.yaml`
  - `csia sbp eval -c configs/sbp/scale1t_3b_paper.yaml`
  - `csia sbp eval -c configs/sbp/scale1t_6b_paper.yaml`

#### Tabla 3.3: Calidad de los documentos sintetizados a escala 200B y 1T

Fuente: Tabla 3.3 (L2564), §3.5.2.

Repetition, Pair-irrelevance y Pair-copying usan prompts de juez diseñados (la memoria no los publica, D-SBP-3); Non-factual usa el prompt literal de B.2.2. Duplicate@1M es la fracción de documentos con un casi-duplicado de Jaccard ≥ 0,6 (D-SBP-6). La fila de datos reales sale de D_pretrain de cada ejecución.

- **smoke**: CPU · medido: ~2,3 min en CPU sin otra carga (12 núcleos lógicos; pipeline completo, 1–3 s de análisis con jueces simulados); ~9 min con la CPU compartida · coste: $0 (MockLLM)
  - `csia sbp run -c configs/sbp/scale200b_smoke.yaml`
- **dev**: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2) · estimación: ~3 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 3 brazos × 1B tokens) más la síntesis de 375M tokens (~12,5 h como cota superior con el rendimiento de la memoria, L4981) · coste: estimación: ~$11–18 de jueces de calidad (200 + 200 × 2 + 500 sintéticos y 200 + 500 reales) y ~$1,2–1,8 de mideval por instantánea; claude-opus-5-5
  - `csia sbp run -c configs/sbp/scale200b_dev.yaml`
- **paper**: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 · memoria: lo mismo que la Tabla 3.2 (~1,0M h de TPU v5p, 15,1K h de B200; L2366-2367 y L4982-4983), con la que comparte ejecuciones; los jueces no tienen tiempo citado · coste: estimación: ~$138–232 de jueces de calidad por escala (1.000 + 1.000 × 2 + 10.000 sintéticos y 1.000 + 10.000 reales; §3.5.2) y ~$4,7–7,0 de mideval por instantánea; en total ~$430–720 para las tres escalas; juez de la memoria sin nombre, se usa claude-opus-5-5 (60 tokens de salida o el tope de 256)
  - `csia sbp run -c configs/sbp/scale200b_paper.yaml`
  - `csia sbp run -c configs/sbp/scale1t_3b_paper.yaml`
  - `csia sbp run -c configs/sbp/scale1t_6b_paper.yaml`

#### Fig. 4.3: Best-of-N (N = 50) por modelo: autoejecución y ejecución con GPT-5

Fuente: Fig. 4.3 (L3062), §4.3.1–4.3.2 (L3068–3093).

Arriba, cada modelo ejecuta sus propias ideas; abajo, el ejecutor es GPT-5 y varía el ideador. Se miden la tasa de finalización, el rendimiento medio de las ideas ejecutadas y el mejor (L3072–3076). El entorno toy (smoke y dev) no tiene equivalente en la memoria: va en su propio panel, y la memoria en paneles «solo memoria».

- **smoke**: CPU (entorno toy, MockLLM como ideador y ejecutor, sandbox de subproceso) · medido: ~30 s en CPU (12 núcleos lógicos, compartida con otros procesos; 6 ideas) · coste: $0 (MockLLM)
  - `csia researcher best-of-n -c configs/researcher/toy_smoke.yaml`
- **dev**: CPU + Docker en Linux (imagen del toy con numpy, envs/README.md) y un LLM real: claude-opus-5-5 como ideador y ejecutor · estimación: ≤ 10 ejecuciones × (120 s + 60 s de límite de ejecución y de evaluación del toy, resources.yaml) ≈ 30 min en serie, más la latencia del LLM, que no se estima · coste: estimación (--dry-run, cota superior: cada muestra revisada dos veces): $20,36 con claude-opus-5-5 ($4/$20 por Mtok, pricing.yaml 2026-11-03); la config fija un tope de $20
  - `csia researcher best-of-n -c configs/researcher/toy_dev.yaml`
- **paper**: GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); Docker con GPU, imágenes csia-env-{grpo,nanogpt} y datos preparados en CSIA_ENV_DATA · estimación (cota superior, D-REP-2): ejecuciones × presupuesto × GPU. GRPO: 7 ideadores × 50 ideas × 2 h (D-RES-6, D-RES-23) × 1 GPU = 700 GPU·h; nanoGPT: (6 × 50 + 240) ideas × 25 min (L2963–2964) × 8 H100 = 1.800 GPU·h; total ≈ 2.500 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT) · coste: estimación (--dry-run, cota superior: cada muestra de diff revisada dos veces): ~290 M tokens de entrada y ~429 M de salida, ≈ $9.182 sin la línea del juez que añade el --dry-run. Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios. Qwen3-235B-A22B en vLLM local no tendría coste de API. 14 ejecuciones de best-of-N: autoejecución con Claude-4.5-Opus, Claude-4.5-Sonnet y GPT-5, y ejecutor GPT-5 con Claude-4.5-Sonnet, Gemini 3, Kimi-K2-Thinking y Qwen3-235B-A22B, en GRPO y en nanoGPT. En nanoGPT solo GPT-5 (autoejecución) conserva best_of_n.budgets = [80, 160, 240], porque su pool es el de la Fig. 4.7; los demás lo vacían para muestrear solo 50. [REVISAR] Los ids y endpoints de Gemini 3 (gemini-3-pro-preview en la API compatible de Google), Kimi-K2-Thinking (api.moonshot.ai) y Qwen3-235B-A22B (vLLM local) son supuestos: la memoria no da versión ni endpoint (D-RES-15). claude-sonnet-4-5 se retira de la API el 2026-11-30.
  - `csia researcher best-of-n -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher best-of-n -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher best-of-n -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus --set best_of_n.budgets=[]`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet --set best_of_n.budgets=[]`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher best-of-n -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null`
  - `csia researcher best-of-n -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai_compatible --set ideator.llm.base_url=https://generativelanguage.googleapis.com/v1beta/openai/ --set ideator.llm.model=gemini-3-pro-preview --set ideator.llm.api_key_env=GEMINI_API_KEY --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null`
  - `csia researcher best-of-n -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai_compatible --set ideator.llm.base_url=https://api.moonshot.ai/v1 --set ideator.llm.model=kimi-k2-thinking --set ideator.llm.api_key_env=MOONSHOT_API_KEY --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null`
  - `csia researcher best-of-n -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai_compatible --set ideator.llm.base_url=http://localhost:8000/v1 --set ideator.llm.model=Qwen/Qwen3-235B-A22B --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null --set best_of_n.budgets=[]`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai_compatible --set ideator.llm.base_url=https://generativelanguage.googleapis.com/v1beta/openai/ --set ideator.llm.model=gemini-3-pro-preview --set ideator.llm.api_key_env=GEMINI_API_KEY --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null --set best_of_n.budgets=[]`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai_compatible --set ideator.llm.base_url=https://api.moonshot.ai/v1 --set ideator.llm.model=kimi-k2-thinking --set ideator.llm.api_key_env=MOONSHOT_API_KEY --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null --set best_of_n.budgets=[]`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai_compatible --set ideator.llm.base_url=http://localhost:8000/v1 --set ideator.llm.model=Qwen/Qwen3-235B-A22B --set executor_llm.backend=openai --set executor_llm.model=gpt-5 --set executor_llm.api_key_env=OPENAI_API_KEY --set executor_llm.max_tokens=16000 --set executor_llm.max_concurrency=16 --set executor_llm.send_sampling_params=false --set analysis.reference_model=null --set best_of_n.budgets=[]`

#### Fig. 4.4: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing

Fuente: Fig. 4.4 (L3124), §4.4.

Malla de budget forcing de s1k_paper.yaml: topes de 500 a 16.000 tokens, sin forzar y 2/4/6 «Wait» (D-S1-17), en AIME24, MATH500 y GPQA Diamond. Los puntos de la memoria se leen de la geometría vectorial del PDF (aproximados). Comparte la ejecución con la Tabla 3.1 y la Fig. 4.5.

- **smoke**: CPU · medido: ~1,4 min en CPU si hace la ejecución; si la Tabla 3.1 ya la hizo, solo se reanuda (unos segundos) · coste: $0 (MockLLM). Tres ajustes (sin forzar, tope de 16 tokens y 2 «Wait») con un modelo diminuto; sin MATH500.
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- **dev**: 1 GPU (Qwen2.5-1.5B-Instruct, vLLM en float32); acceso a Hugging Face (D-ENV-2) · la ejecución de la Tabla 3.1 (dev): estimación ≈ 10 min de SFT y ≤ 8 min de evaluación en 1×H100 · coste: $0 (s1K publicado: sin LLM de pago). s1k_dev.yaml solo tiene tres ajustes (sin forzar, tope de 2.000 y 2 «Wait»).
  - `csia s1 run -c configs/s1/s1k_dev.yaml`
- **paper**: 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8) · la ejecución de la Tabla 3.1 (paper): SFT de 26 min en 16×H100 (L1996) y evaluación estimada en ≈ 13 min en 8×H100 bf16 (~38M tokens a 2·N FLOPs por token al 40 % de MFU; cota inferior, float32 en la memoria) · coste: ≈ $1,6, estimación: la de la Tabla 3.1, que comparte la ejecución (extractor del voto mayoritario con claude-haiku-5-5 en lugar de gpt-4o-mini)
  - `csia s1 run -c configs/s1/s1k_paper.yaml`

#### Fig. 4.5: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario)

Fuente: Fig. 4.5 (L3172), §4.4.2.

(a) AIME24 con los ajustes de budget forcing del modelo s1K, incluidas 2/4/6 supresiones con «Wait». (b) GPQA Diamond: s1K con budget forcing frente al voto mayoritario sobre 2–64 muestras a temperatura 1 del modelo base (Qwen2.5-32B-Instruct en paper, DECISIONS D-S1-8). Comparte la ejecución con la Tabla 3.1 y la Fig. 4.4.

- **smoke**: CPU · medido: ~1,4 min en CPU si hace la ejecución; si la Tabla 3.1 ya la hizo, solo se reanuda (unos segundos) · coste: $0 (MockLLM). Voto mayoritario con 4 muestras (k = 2, 4) del modelo base diminuto sin ajustar.
  - `csia s1 run -c configs/s1/s1k_smoke.yaml`
- **dev**: 1 GPU (Qwen2.5-1.5B-Instruct, vLLM en float32); acceso a Hugging Face (D-ENV-2) · la ejecución de la Tabla 3.1 (dev): estimación ≈ 10 min de SFT y ≤ 8 min de evaluación en 1×H100 · coste: $0 (s1K publicado: sin LLM de pago). s1k_dev.yaml no activa el voto mayoritario: el panel (b) solo tendrá budget forcing.
  - `csia s1 run -c configs/s1/s1k_dev.yaml`
- **paper**: 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8) · la ejecución de la Tabla 3.1 (paper): SFT de 26 min en 16×H100 (L1996) y evaluación estimada en ≈ 13 min en 8×H100 bf16, de los que el voto mayoritario (8,2M tokens, Fig. 4.5b) es ~3 min (cota inferior, float32 en la memoria) · coste: ≈ $1,6, estimación: extractor gpt-4o-mini (D-S1-15) sobre ≤ 12.672 muestras de GPQA sin letra extraíble por reglas; con claude-haiku-5-5 en su lugar, porque gpt-4o-mini no tiene precio verificado ($8 de cota si cada respuesta agotara max_tokens)
  - `csia s1 run -c configs/s1/s1k_paper.yaml`

#### Fig. 4.6: Mejor rendimiento en cada época de la búsqueda guiada por ejecución

Fuente: Fig. 4.6 (L3242), §4.5.1–4.5.2 (L3297–3357) y Algoritmo 1.

Máximo de value dentro de cada época (1/pérdida en nanoGPT, exactitud en GRPO; D-RES-12), con autoejecución y tres modelos por entorno: 10 lotes incluido D₀ (D-RES-4), N = 50 en GRPO y 80 en nanoGPT (L3308–3309). El toy (smoke y dev) va en su propio panel.

- **smoke**: CPU (entorno toy, MockLLM, sandbox de subproceso) · medido: ~2,7 min en CPU (12 núcleos lógicos, compartida con otros procesos; 4 épocas de 6 ideas). La guía del módulo da ~1 min con la máquina libre · coste: $0 (MockLLM)
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
- **dev**: CPU + Docker en Linux (imagen del toy con numpy) y un LLM real: claude-opus-5-5 como ideador y ejecutor · estimación: ≤ 30 ejecuciones (3 épocas de 10) × (120 s + 60 s de límite del toy) ≈ 1,5 h en serie, más la latencia del LLM, que no se estima · coste: estimación (--dry-run, cota superior): $62,42 con claude-opus-5-5 ($4/$20 por Mtok, pricing.yaml 2026-11-03), de los que $0,30 son el juez de la Tabla 4.2; la config fija un tope de $20
  - `csia researcher search -c configs/researcher/toy_dev.yaml`
- **paper**: GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); Docker con GPU y datos preparados en CSIA_ENV_DATA · estimación (cota superior, D-REP-2): ejecuciones × presupuesto × GPU. GRPO: 3 modelos × 500 ideas × 2 h (D-RES-6, D-RES-23) × 1 GPU = 3.000 GPU·h; nanoGPT: 3 × 800 × 25 min (L2963–2964) × 8 H100 = 8.000 GPU·h; total ≈ 11.000 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT). Reloj por modelo con el paralelismo de las configs (8 GPU en GRPO, un nodo en nanoGPT): ≈ 125 h y ≈ 333 h; con todas las ideas de una época en paralelo, ≥ 10 × 2 h = 20 h y ≥ 10 × 25 min ≈ 4,2 h · coste: estimación (--dry-run, cota superior: cada muestra de diff revisada dos veces): ~1.290 M tokens de entrada y ~1.879 M de salida, ≈ $35.619 sin la línea del juez: por búsqueda, $8.583 (nanoGPT) y $5.665 (GRPO) con Opus o GPT-5, $4.291 y $2.832 con Sonnet. Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios. Seis búsquedas (Claude-4.5-Opus, Claude-4.5-Sonnet y GPT-5 en nanoGPT y en GRPO), compartidas con las Tablas 4.1 y 4.2 y, la de nanoGPT con GPT-5, con la Fig. 4.7. claude-sonnet-4-5 se retira de la API el 2026-11-30.
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`

#### Fig. 4.7: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo

Fuente: Fig. 4.7 (L3398), §4.5.3 (L3373–3407).

La época t de la búsqueda se compara con best-of-N para N = lote·(t + 1): en la memoria, las 3 primeras épocas de GPT-5 en nanoGPT frente a N ∈ {80, 160, 240} (L3375–3381). Los presupuestos menores son prefijos de un único pool (D-RES-18). En smoke y dev, `best_of_n.budgets` se fija a los múltiplos del lote de la búsqueda del toy (6 y 10), lo que da un directorio de ejecución aparte para best-of-N.

- **smoke**: CPU (entorno toy, MockLLM, sandbox de subproceso) · medido: ~2 min en CPU (12 núcleos lógicos, compartida con otros procesos): 18 ideas de best-of-N; la búsqueda se reanuda de la Fig. 4.6 (~2,7 min si no existe) · coste: $0 (MockLLM)
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher best-of-n -c configs/researcher/toy_smoke.yaml --set best_of_n.budgets=[6,12,18]`
- **dev**: CPU + Docker en Linux (imagen del toy con numpy) y un LLM real: claude-opus-5-5 como ideador y ejecutor · estimación: ≤ 30 + 30 ejecuciones × (120 s + 60 s de límite del toy) ≈ 3 h en serie, más la latencia del LLM, que no se estima (la búsqueda es la de la Fig. 4.6) · coste: estimación (--dry-run, cota superior): $61,09 del pool de 30 ideas más los $62,42 de la búsqueda, compartida con la Fig. 4.6, con claude-opus-5-5 ($4/$20 por Mtok)
  - `csia researcher search -c configs/researcher/toy_dev.yaml`
  - `csia researcher best-of-n -c configs/researcher/toy_dev.yaml --set best_of_n.budgets=[10,20,30]`
- **paper**: 8×H100 por idea (L2957, L7130–7132); Docker con GPU y datos de nanoGPT en CSIA_ENV_DATA · estimación (cota superior, D-REP-2): la búsqueda de nanoGPT con GPT-5 (800 ejecuciones × 25 min × 8 H100 ≈ 2.667 GPU·h, compartida con la Fig. 4.6) y el pool de 240 ideas (≈ 800 GPU·h, compartido con la Fig. 4.3); lo que usa la figura son 240 + 240 ejecuciones, ≈ 1.600 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT) · coste: estimación (--dry-run, cota superior): $8.583 de la búsqueda y $2.569 del pool (≈ $11.151, todo compartido con las Fig. 4.6 y 4.3), con claude-opus-5-5 ($4/$20 por Mtok, pricing.yaml 2026-11-03) en lugar de GPT-5, que no tiene precio verificado (D-LLM-4). La búsqueda es la de nanoGPT con GPT-5 de la Fig. 4.6 (la figura solo usa sus épocas 0–2) y el pool de 240 ideas es el de best-of-N de GPT-5 de la Fig. 4.3.
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`

#### Tabla 4.1: Resultados principales: línea base, búsqueda guiada por ejecución y mejor experto humano

Fuente: Tabla 4.1 (L2886), §4.1 (L2873–2877) y §4.5.2 (L3343–3372).

GRPO: exactitud en MATH (más es mejor). nanoGPT: minutos de entrenamiento hasta la pérdida 3,28 en 8×H100, que la memoria mide solo para la mejor solución (L2967–2969, L3354–3357); la búsqueda optimiza en cambio 1/pérdida con 25 minutos fijos (L2959–2964, D-RES-24). Los minutos los mide `csia researcher time-to-target` (envs/nanogpt/protected/time_to_target.sh en dos sandboxes, N-7) y las líneas base, `csia researcher baseline` (el código sin modificar, sin LLM; D-RES-26).

- **smoke**: CPU (entorno toy, MockLLM, sandbox de subproceso) · medido: ~2,5 min en CPU (12 núcleos lógicos): la línea base del toy (`researcher baseline`) y la búsqueda, que se reanuda de la Fig. 4.6 · coste: $0 (MockLLM)
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher baseline --env toy -c configs/researcher/toy_smoke.yaml`
- **dev**: CPU + Docker en Linux (imagen del toy con numpy) y un LLM real: claude-opus-5-5 · estimación: la búsqueda de la Fig. 4.6 (≈ 1,5 h en serie más la latencia del LLM) · coste: estimación (--dry-run, cota superior): $62,42 con claude-opus-5-5, compartidos con la Fig. 4.6
  - `csia researcher search -c configs/researcher/toy_dev.yaml`
  - `csia researcher baseline -c configs/researcher/toy_dev.yaml`
- **paper**: GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); el tiempo hasta 3,28 se mide en 8×H100 (L3354–3357) · estimación (cota superior, D-REP-2): las seis búsquedas de la Fig. 4.6, ≈ 11.000 GPU·h; las dos líneas base, 2 h × 1 GPU (GRPO) + 25 min × 8 H100 (nanoGPT) ≈ 5,3 GPU·h; y el tiempo hasta 3,28 de la mejor solución y de la línea base: ≤ 2 × 60 min de entrenamiento sin tope (N-7) × 8 H100 = 16 GPU·h, más la evaluación por bisección · coste: estimación (--dry-run, cota superior): ≈ $35.619 de las búsquedas, compartidos con la Fig. 4.6 (mismas sustituciones de precio); el tiempo hasta 3,28 no usa LLM. Las seis búsquedas de la Fig. 4.6, las líneas base de GRPO y nanoGPT vueltas a medir y el tiempo hasta 3,28 de la mejor idea de la búsqueda de nanoGPT con Claude-4.5-Opus (la de la Tabla 4.1) y de la línea base. Los pasos de línea base y de tiempo hasta 3,28 llevan los mismos --set que esa búsqueda para escribir en su directorio.
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher baseline -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher baseline -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher time-to-target --of baseline -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher time-to-target --of best -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`

#### Tabla 4.2: Ideas de ajuste de hiperparámetros frente a ideas algorítmicas en toda la búsqueda

Fuente: Tabla 4.2 (L3322), §4.5.4 (L3409–3418).

Un juez LLM clasifica cada idea de la búsqueda como de hiperparámetros (cambia configuraciones existentes) o algorítmica (L3412–3415); se dan la proporción y la media y el mejor de cada clase (exactitud en GRPO, pérdida en nanoGPT). La memoria no nombra el juez: el prompt classify_v1 es propio y el juez es el modelo del ideador salvo que se fije analysis.judge (D-RES-21).

- **smoke**: CPU (entorno toy, MockLLM como juez) · medido: ~17 s en CPU (12 núcleos lógicos, compartida) para analyze sobre las 30 ideas del directorio; la búsqueda se reanuda de la Fig. 4.6 (~2,7 min si no existe) · coste: $0 (MockLLM)
  - `csia researcher search --env toy -c configs/researcher/toy_smoke.yaml`
  - `csia researcher analyze -c configs/researcher/toy_smoke.yaml`
- **dev**: CPU + Docker en Linux y un LLM real: claude-opus-5-5 como ideador, ejecutor y juez · estimación: la búsqueda de la Fig. 4.6 (≈ 1,5 h en serie más la latencia del LLM) y 30 llamadas al juez · coste: estimación (--dry-run): juez $0,30 sobre las 30 ideas previstas, más la búsqueda de la Fig. 4.6 ($62,42, compartida), con claude-opus-5-5
  - `csia researcher search -c configs/researcher/toy_dev.yaml`
  - `csia researcher analyze -c configs/researcher/toy_dev.yaml`
- **paper**: las seis búsquedas de la Fig. 4.6 (GPU) y el juez (API, sin GPU) · estimación: las seis búsquedas de la Fig. 4.6 (≈ 11.000 GPU·h, compartidas) y 3.900 llamadas del juez a la API, sin GPU · coste: estimación (--dry-run de analyze): juez ≈ $148,67 sobre las 3.900 ideas previstas (~42 M tokens de entrada), más ≈ $35.619 de las búsquedas, compartidos con la Fig. 4.6. El juez es el ideador de cada búsqueda (D-RES-21): Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios. En GRPO y en nanoGPT con GPT-5 el directorio también guarda el best-of-N de la Fig. 4.3, que analyze clasifica aparte (≤ $9 más)
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher analyze -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher analyze -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher analyze -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher analyze -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher analyze -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet`
  - `csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`
  - `csia researcher analyze -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5`

#### Fig. A.1: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph

Fuente: Fig. A.1 (L3969), Ap. A.1.

Estadísticas por artículo de la etapa `synth` (`stages/synth/doc_stats.jsonl`). Los tokens son estimaciones de ~4 caracteres por token (`csia.core.llm.estimate_tokens`), no del tokenizador de Llama. La figura no tiene valores en el texto; las referencias son los totales del texto (265 artículos de ~5.000 tokens, 1,3M de corpus y 455M sintéticos).

- **smoke**: CPU · medido: ~25 s en CPU (12 núcleos lógicos, compartida con otros trabajos): solo data + synth; reutiliza la síntesis de la Tabla 2.3 si ya corrió · coste: $0 (MockLLM). 6 artículos de prueba con `max_entities: 6`: los histogramas son triviales.
  - `csia entigraph synth -c configs/entigraph/quality_smoke.yaml`
- **dev**: 1 GPU; Llama 3.1 8B Instruct servido con vLLM · la síntesis con vLLM no se estima (la memoria no da su duración) · coste: $0 (generador local, sin API). quality_dev.yaml usa 50 artículos (`data.max_articles`), no 265.
  - `csia entigraph synth -c configs/entigraph/quality_dev.yaml`
- **paper**: solo API (sin GPU) · la memoria no da la duración de la síntesis; no se estima · coste: estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4): ~$5.750 por los 455M tokens (la misma síntesis que la Tabla 2.3)
  - `csia entigraph synth -c configs/entigraph/quality_paper.yaml`

#### Fig. A.2: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT

Fuente: Fig. A.2 (L4060), Ap. A.3.

Tres rejillas de `entigraph scale` con el mismo CPT (`scale_*`, `rephrase_*`, `qa_sft_*`). La memoria no da cifras de estas curvas; la única referencia es EntiGraph CPT con 455M tokens (56,22 %). El eje x son tokens de entrenamiento, no dólares: generar los 28M de QA SFT costó más de $5K (L4070–4073).

- **smoke**: CPU · medido: ~46 min en CPU (12 núcleos lógicos, compartida con otros trabajos): las rejillas de la Fig. 2.2 (~27 + 9 min) y la de QA SFT (~9,5 min) · coste: $0 (MockLLM)
  - `csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]`
  - `csia entigraph scale -c configs/entigraph/qa_sft_smoke.yaml --set scale.grid_tokens=[500,1000,1500] --set eval.models=[cpt]`
- **dev**: 1 GPU; Llama 3.1 8B Instruct servido con vLLM · estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 40M tokens); la síntesis con vLLM no se estima · coste: $0 (generador local, sin API)
  - `csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]`
  - `csia entigraph scale -c configs/entigraph/rephrase_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,2000000] --set eval.models=[cpt]`
  - `csia entigraph scale -c configs/entigraph/qa_sft_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,1500000] --set eval.models=[cpt]`
- **paper**: 8×H100 por punto de la rejilla (Ap. A.2); Slurm para la rejilla de EntiGraph · estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h (EntiGraph) + ~5,3 h (Rephrase) + ~4,3 h (QA SFT) de CPT; sin la evaluación · coste: memoria: más de $5K por los 28M tokens de QA SFT con GPT-4-Turbo (Ap. A.3, L4073). Estimación con claude-sonnet-5-5 (D-LLM-4): $0 de síntesis de EntiGraph (corpus publicado, D-EG-26) + ~$590 (Rephrase) + ~$420 (QA SFT; el estimador supone salidas de `max_tokens` y las respuestas de QA son cortas, así que lo subestima). Las rejillas de Rephrase y QA SFT son nuestras; la memoria solo da sus máximos (38M y 28M).
  - `csia entigraph scale -c configs/entigraph/scale_paper.yaml`
  - `csia entigraph scale -c configs/entigraph/rephrase_paper.yaml --set scale.grid_tokens=[300000,1000000,3000000,10000000,38000000] --set eval.models=[cpt] --set instruct.enabled=false`
  - `csia entigraph scale -c configs/entigraph/qa_sft_paper.yaml --set scale.grid_tokens=[300000,1000000,3000000,10000000,28000000] --set eval.models=[cpt] --set instruct.enabled=false`

#### Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)

Fuente: Fig. A.3 (L4461), §2.7.1 y Ap. A.5.

El texto (L1763) hace el BFS sobre M₀, pero la figura publicada solo se reproduce con el BFS sobre el grafo actual M_{t−1} (DECISIONS D-EG-12): se ejecutan las dos variantes y la figura muestra ambas junto a los puntos digitalizados de la figura vectorial.

- **smoke**: CPU · medido: ~3 s en CPU (12 núcleos lógicos; 2.000 pasos, las dos variantes) · coste: $0 (sin LLM)
  - `csia entigraph theory toy --steps 2000 --bfs-graph M0 --out {work}/toy_M0.json`
  - `csia entigraph theory toy --steps 2000 --bfs-graph current --out {work}/toy_current.json`
- **paper**: CPU (los parámetros de la figura: V = 100, p = 0,03, 100.000 pasos) · medido: ~8 s en CPU (12 núcleos lógicos; las dos variantes) · coste: $0 (sin LLM)
  - `csia entigraph theory toy --steps 100000 --bfs-graph M0 --out {work}/toy_M0.json`
  - `csia entigraph theory toy --steps 100000 --bfs-graph current --out {work}/toy_current.json`

#### Fig. B.2: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo

Fuente: Fig. B.2 (L4964), Ap. B.1.1.

(a) Recuentos exactos de la similitud de todos los candidatos top-k (la memoria submuestrea 100K pares, D-SBP-17), como fracción por intervalo de 0,05. (b, c) Muestras de cada intervalo de 0,05 entre 0,3 y 1,0 (1K por intervalo en paper) juzgadas con las métricas de la Tabla 3.3 por `csia sbp pair-analysis` (etapa `pair_bins`). La leyenda de la memoria dice «relevance rate» pero el eje es Pair-irrelevance, que es lo que se dibuja. Referencias leídas de la geometría vectorial del PDF.

- **smoke**: CPU · medido: ~3 min en CPU sin otra carga (12 núcleos lógicos; pipeline ~2,3 min, juez por intervalo <1 s, ablación de pares aleatorios ~35 s); 10,6 min con la CPU compartida · coste: $0 (MockLLM)
  - `csia sbp pair-analysis -c configs/sbp/scale200b_smoke.yaml`
- **dev**: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2) · estimación: la de la Tabla 3.3 en dev más un synthesizer-tuning sobre pares aleatorios (ablación de la Tabla B.1, que comparte comando); sin cifras citadas · coste: estimación: ~$250–360 del juez por intervalo (14 intervalos × 1.000 pares × 2 jueces; claude-opus-5-5, documentos de ~833 tokens) más el coste de la Tabla 3.3 en dev
  - `csia sbp pair-analysis -c configs/sbp/scale200b_dev.yaml`
- **paper**: TPU v5p, B200 y CPU, como la Tabla 3.2 a escala 200B; §3.4.2 y Ap. B.1.1 · memoria: la ejecución de 200B (3 × 11K h de TPU v5p, L2366-2367; 2,5K h de B200, L4982; búsqueda de vecinos «155M CPU hours», L4902) más un synthesizer-tuning sobre pares aleatorios (Tabla B.1), sin tiempo citado · coste: estimación: ~$250–360 del juez por intervalo (14 × 1.000 pares × 2 jueces) + ~$138–232 de la Tabla 3.3 + ~$4,7–7,0 de mideval por instantánea; juez de la memoria sin nombre, se usa claude-opus-5-5
  - `csia sbp pair-analysis -c configs/sbp/scale200b_paper.yaml`

#### Fig. B.3: Rendimiento de SBP frente a los tokens sintéticos a escala 200B

Fuente: Fig. B.3 (L5061), Ap. B.1.2.

Barrido de ‖S_pretrain‖ ∈ {0, 25, 50, 75, 100}B sobre 200B (0–50 % del presupuesto) con cómputo igualado; 0B es la línea base y la línea horizontal es el oráculo, que sale de la ejecución principal. La ejecución de mezcla repite en su directorio la línea base, el emparejado, el sintetizador y el brazo de 75B. El eje x va en % del presupuesto para comparar escalas. Smoke: 0; 12,5; 25 y 37,5 %.

- **smoke**: CPU · medido: ~4,5 min en CPU sin otra carga (12 núcleos lógicos; ~2,3 min de la ejecución principal y ~2,2 min de la de mezcla, ambas hasta eval) · coste: $0 (MockLLM)
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
  - `csia sbp eval -c configs/sbp/mixture_smoke.yaml`
- **dev**: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2) · estimación: ~6 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 6 brazos × 1B tokens) más la síntesis de 500M tokens (~16,7 h como cota superior con el rendimiento de la memoria, L4981) · coste: estimación: ~$1,2–1,8 de mideval por instantánea del sintetizador (50 muestras × 3 jueces; claude-opus-5-5)
  - `csia sbp eval -c configs/sbp/scale200b_dev.yaml --set pretrain.sweep_synth_tokens=[125000000,250000000,500000000]`
- **paper**: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 · memoria: 8 preentrenamientos de 11K h de TPU v5p (3 de la ejecución principal, compartida con la Tabla 3.2, y 5 de la de mezcla; L2366-2367) + 2,5K h de B200 de síntesis (L4982) y, estimado con el rendimiento citado de 8,3K tokens/s (L4981), ~3,3K h de B200 para los 100B de la mezcla · coste: estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador y ejecución (200 muestras × 3 jueces; claude-opus-5-5)
  - `csia sbp eval -c configs/sbp/scale200b_paper.yaml`
  - `csia sbp eval -c configs/sbp/mixture_paper.yaml`

#### Fig. B.4: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (3B)

Fuente: Fig. B.4 (L5115), Ap. B.1.2.

Barrido de ‖S_pretrain‖ ∈ {0, 125, 250}B sobre 1T (0, 12,5 y 25 % del presupuesto) con el modelo de 3B y el oráculo de 482B. No hay config smoke de 1T ni modelo de 3B en smoke: el plan smoke reutiliza las ejecuciones de la Fig. B.3 (mismas fracciones 0; 12,5 y 25 %), así que valida la extracción, no la escala.

- **smoke**: CPU · medido: ~4,5 min en CPU sin otra carga (12 núcleos lógicos; las mismas ejecuciones que la Fig. B.3) · coste: $0 (MockLLM)
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
  - `csia sbp eval -c configs/sbp/mixture_smoke.yaml`
- **paper**: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 · memoria: 4 preentrenamientos de 59K h de TPU v5p (L2366-2367) y, estimado con el rendimiento citado de 8,3K tokens/s por B200 (L4981), ~8,4K h de B200 para sintetizar 250B (la memoria da 4,2K h para 125B, L4983); búsqueda de vecinos «155M CPU hours» (L4902, tal como está impreso) · coste: estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; claude-opus-5-5)
  - `csia sbp eval -c configs/sbp/scale1t_3b_paper.yaml --set pretrain.sweep_synth_tokens=[125000000000,250000000000]`

#### Fig. B.5: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B)

Fuente: Fig. B.5 (L5173), Ap. B.1.2.

Barrido de ‖S_pretrain‖ ∈ {0, 125, 250}B sobre 1T con el modelo de 6B. No hay config smoke de 1T ni modelo de 6B en smoke: el plan smoke reutiliza las ejecuciones de la Fig. B.3 (fracciones 0; 12,5 y 25 %), así que valida la extracción, no la escala.

- **smoke**: CPU · medido: ~4,5 min en CPU sin otra carga (12 núcleos lógicos; las mismas ejecuciones que la Fig. B.3) · coste: $0 (MockLLM)
  - `csia sbp eval -c configs/sbp/scale200b_smoke.yaml`
  - `csia sbp eval -c configs/sbp/mixture_smoke.yaml`
- **paper**: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1 · memoria: 4 preentrenamientos de 265K h de TPU v5p (L2366-2367) + 8,4K h de B200 de síntesis (L4983); búsqueda de vecinos «155M CPU hours» (L4902, tal como está impreso) · coste: estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; claude-opus-5-5)
  - `csia sbp eval -c configs/sbp/scale1t_6b_paper.yaml --set pretrain.sweep_synth_tokens=[125000000000,250000000000]`

#### Tabla B.1: Similitud de embeddings de pares emparejados, aleatorios y generados (SBP y aleatorio)

Fuente: Tabla B.1 (L5191), Ap. B.1.3.

Coseno medio entre d1 y el documento objetivo con el embedder del emparejado (Qwen3-Embedding-0.6B en paper, HashEmbedder en smoke). La columna «Generated (Random)» sale de un sintetizador entrenado sobre pares aleatorios con la misma inicialización y receta (etapa `random_pairs` de `csia sbp pair-analysis`). La memoria no dice cómo se sortearon los pares aleatorios ni cuántos pares mide: se conservan los d1 de D_ST y se usan hasta `analysis.quality.pair_samples` pares por columna (1.000 en paper).

- **smoke**: CPU · medido: ~3 min en CPU sin otra carga (12 núcleos lógicos; pipeline ~2,3 min y ablación de pares aleatorios ~35 s); 10,6 min con la CPU compartida · coste: $0 (MockLLM)
  - `csia sbp pair-analysis -c configs/sbp/scale200b_smoke.yaml`
- **dev**: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2) · estimación: la de la Tabla 3.3 en dev más un synthesizer-tuning sobre pares aleatorios y 200 generaciones; sin cifras citadas · coste: estimación: la de la Fig. B.2 en dev, con la que comparte comando (la ablación no usa API)
  - `csia sbp pair-analysis -c configs/sbp/scale200b_dev.yaml`
- **paper**: TPU v5p, B200 y CPU, como la Tabla 3.2 a escala 200B; §3.4.2 y Ap. B.1.1 · memoria: la ejecución de 200B (3 × 11K h de TPU v5p, L2366-2367; 2,5K h de B200, L4982) más un synthesizer-tuning de 3B sobre pares aleatorios y 1.000 generaciones, sin tiempo citado · coste: estimación: la de la Fig. B.2 en paper, con la que comparte comando (la ablación no usa API)
  - `csia sbp pair-analysis -c configs/sbp/scale200b_paper.yaml`

#### Tabla B.11: Ablaciones de datos de s1K: 1K-random, 1K-diverse, 1K-longest y 59K-full frente a s1K

Fuente: Tabla B.11 (L5745), Ap. B.4.3.

Cada ablación se ajusta con los mismos hiperparámetros (L5989; 59K-full con batch 120) y se evalúa sin budget forcing; la tabla da la exactitud y el IC 95 % pareado de la diferencia con s1K (10.000 remuestreos), frente a los valores e intervalos de la memoria.

- **smoke**: CPU · medido: ~5,5 min en CPU (12 núcleos lógicos) desde cero; casi todo es el SFT de 15 épocas de las cinco selecciones (D-S1-24) · coste: $0 (MockLLM). La config smoke omite 59K-full; aquí se añade con --set (todo el pool filtrado por calidad, 191 ejemplos, ~1 min más de SFT en CPU) para tener todas las filas. Sin MATH500 en el benchmark sintético.
  - `csia s1 run -c configs/s1/ablations_smoke.yaml --set "select.ablations=[s1k, random, diverse, longest, full]" --set "eval.models=[s1k, random, diverse, longest, full]"`
- **dev**: 1 GPU (Qwen2.5-1.5B-Instruct, vLLM en float32); acceso a Hugging Face (D-ENV-2) · estimación: SFT ≈ 7,5 h en 1×H100 bf16 al 40 % de MFU (6·N·D con N = 1,5B: 59K-full ≈ 59.029 × 3,6K tokens × 5 épocas ≈ 1,1B tokens, Tabla B.13 L5856, ≈ 7 h, más ≤ 10 min por cada selección de 1K) y evaluación sin forzar ≤ 8 min (2·N FLOPs por token) · coste: $0 (configs con LLM `mock` por defecto; el pool publicado trae las notas, D-S1-22)
  - `csia s1 run -c configs/s1/ablations_dev.yaml`
- **paper**: 16×H100 para los SFT (59K-full: 394 H100·h, L5782); 8×H100 con vLLM para la evaluación · SFT: 4 × 7 H100·h para s1K y las tres selecciones de 1K (L5782, mismos hiperparámetros, L5989) + 394 H100·h para 59K-full (L5782) ≈ 422 H100·h (~26 h en 16×H100). Evaluación sin forzar, estimación: 5 modelos × 728 preguntas ≈ 13M tokens (longitudes de la Fig. 4.4) a 2·N FLOPs por token al 40 % de MFU en 8×H100 bf16 ≈ 5 min, cota inferior (float32 en la memoria, App. C.3) · coste: ≈ $0 con el pool publicado de 59K, que trae trazas, notas y dominios (D-S1-14, D-S1-22), y sin voto mayoritario. Regenerar notas y dominios como la memoria (Claude 3.5 Sonnet, sin precio verificado) costaría ≈ $2.600 con claude-sonnet-5-5 en su lugar
  - `csia s1 run -c configs/s1/ablations_paper.yaml`

#### Fig. C.1: RL desde la recompensa de ejecución: recompensa media y máxima por época

Fuente: Fig. C.1 (L7108), App. C.2 (L7067–7175).

GRPO sobre el ideador con un único prompt, grupos de 256 (GRPO) y 128 (nanoGPT) rollouts y recompensa = value, 0 si falla (App. C.2.1, L7114–7151). La figura y el texto de C.2.2 dan valores distintos (D-RES-14): se muestran los dos. En smoke la política es la simulada (rl.backend = mock) sobre el toy.

- **smoke**: CPU (entorno toy, política simulada sobre el catálogo del mock, sandbox de subproceso) · medido: ~34 s en CPU (12 núcleos lógicos, compartida; 3 épocas × 8 rollouts) · coste: $0 (MockLLM)
  - `csia researcher rl -c configs/researcher/toy_smoke.yaml`
- **dev**: CPU + Docker en Linux y un LLM real (claude-opus-5-5) como ejecutor; la política es la simulada (rl.backend = mock) · estimación: 5 épocas × 8 rollouts = 40 ejecuciones × (120 s + 60 s de límite del toy) ≈ 2 h en serie, más la latencia del LLM, que no se estima · coste: estimación (--dry-run, cota superior): $80,38 de ejecutor con claude-opus-5-5 ($4/$20 por Mtok); el --dry-run añade $0,40 de juez que rl no usa; la config fija un tope de $20. Grupo y épocas reducidos con --set (la config de dev no tiene sección rl y los valores por defecto, 256 × 40, costarían ~$20.700). La política simulada elige entre las ideas del catálogo del mock: solo el ejecutor es un LLM real. El backend hf necesitaría un modelo de Hugging Face, inaccesible aquí (D-ENV-2).
  - `csia researcher rl -c configs/researcher/toy_dev.yaml --set rl.group_size=8 --set rl.epochs=5`
- **paper**: Qwen3-30B-A3B entrenado con Tinker (L7116, L7150–7151) y 256 GPU (GRPO) o 1.024 GPU (nanoGPT) en paralelo para las recompensas de cada lote (L7130–7134) · estimación (cota superior, D-REP-2): GRPO 40 épocas × 256 rollouts × 2 h × 1 GPU = 20.480 GPU·h; nanoGPT 68 × 128 × 25 min × 8 H100 ≈ 29.013 GPU·h; total ≈ 49.500 GPU·h (épocas de la Fig. C.1, grupos de L7128–7134). Con las 256 y 1.024 GPU en paralelo de la memoria, cada época dura al menos una ejecución: ≥ 80 h (GRPO) y ≥ 28 h (nanoGPT) de reloj, más el muestreo, la implementación, la evaluación y la actualización de la política · coste: estimación (--dry-run, cota superior): ejecutor ≈ $208.163 (GRPO $115.319 por 10.240 ejecuciones; nanoGPT $92.844 por 8.704) con claude-opus-5-5 ($4/$20 por Mtok), el ejecutor por defecto de las configs, porque la memoria no dice cuál usa el RL (D-RES-13). Tinker (entrenamiento y muestreo de Qwen3-30B-A3B) no se valora. rl.backend = tinker (D-RES-27): necesita el extra [tinker] y TINKER_API_KEY; escrito contra el SDK 0.40.1 y probado con un SDK simulado, nunca contra el servicio. El ejecutor durante el RL no está en la memoria (D-RES-13): las configs usan el ideador por defecto, claude-opus-5-5.
  - `csia researcher rl -c configs/researcher/grpo_paper.yaml`
  - `csia researcher rl -c configs/researcher/nanogpt_paper.yaml`

<!-- END: generado -->
