#!/usr/bin/env bash
# Fig. 4.6: Mejor rendimiento en cada época de la búsqueda guiada por ejecución
# Fuente: Fig. 4.6 (L3242), §4.5.1–4.5.2 (L3297–3357) y Algoritmo 1.
#
# Escala paper: GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); Docker con GPU y datos preparados en CSIA_ENV_DATA
#   tiempo: estimación (cota superior, D-REP-2): ejecuciones × presupuesto × GPU. GRPO: 3 modelos × 500 ideas × 2 h (D-RES-6, D-RES-23) × 1 GPU = 3.000 GPU·h; nanoGPT: 3 × 800 × 25 min (L2963–2964) × 8 H100 = 8.000 GPU·h; total ≈ 11.000 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT). Reloj por modelo con el paralelismo de las configs (8 GPU en GRPO, un nodo en nanoGPT): ≈ 125 h y ≈ 333 h; con todas las ideas de una época en paralelo, ≥ 10 × 2 h = 20 h y ≥ 10 × 25 min ≈ 4,2 h
#   coste:  estimación (--dry-run, cota superior: cada muestra de diff revisada dos veces): ~1.290 M tokens de entrada y ~1.879 M de salida, ≈ $35.619 sin la línea del juez: por búsqueda, $8.583 (nanoGPT) y $5.665 (GRPO) con Opus o GPT-5, $4.291 y $2.832 con Sonnet. Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
# Escala dev: CPU + Docker en Linux (imagen del toy con numpy) y un LLM real: claude-opus-5-5 como ideador y ejecutor
#   tiempo: estimación: ≤ 30 ejecuciones (3 épocas de 10) × (120 s + 60 s de límite del toy) ≈ 1,5 h en serie, más la latencia del LLM, que no se estima
#   coste:  estimación (--dry-run, cota superior): $62,42 con claude-opus-5-5 ($4/$20 por Mtok, pricing.yaml 2026-11-03), de los que $0,30 son el juez de la Tabla 4.2; la config fija un tope de $20
#   csia researcher search -c configs/researcher/toy_dev.yaml
# Escala smoke: CPU (entorno toy, MockLLM, sandbox de subproceso)
#   tiempo: medido: ~2,7 min en CPU (12 núcleos lógicos, compartida con otros procesos; 4 épocas de 6 ideas). La guía del módulo da ~1 min con la máquina libre
#   coste:  $0 (MockLLM)
#   csia researcher search --env toy -c configs/researcher/toy_smoke.yaml
#
# Uso: bash scripts/reproduce/fig4_6.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig4_6.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/researcher.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig4_6 "$@"
