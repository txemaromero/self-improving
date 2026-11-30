#!/usr/bin/env bash
# Fig. 4.7: Best-of-N frente a búsqueda evolutiva con el mismo presupuesto de muestreo
# Fuente: Fig. 4.7 (L3398), §4.5.3 (L3373–3407).
#
# Escala paper: 8×H100 por idea (L2957, L7130–7132); Docker con GPU y datos de nanoGPT en CSIA_ENV_DATA
#   tiempo: estimación (cota superior, D-REP-2): la búsqueda de nanoGPT con GPT-5 (800 ejecuciones × 25 min × 8 H100 ≈ 2.667 GPU·h, compartida con la Fig. 4.6) y el pool de 240 ideas (≈ 800 GPU·h, compartido con la Fig. 4.3); lo que usa la figura son 240 + 240 ejecuciones, ≈ 1.600 GPU·h; supone que cada ejecución agota su presupuesto (las fallidas terminan antes) y no cuenta la implementación, la evaluación protegida ni el margen de los límites duros (7.500 s en GRPO, 30 min en nanoGPT)
#   coste:  estimación (--dry-run, cota superior): $8.583 de la búsqueda y $2.569 del pool (≈ $11.151, todo compartido con las Fig. 4.6 y 4.3), con claude-opus-5-5 ($4/$20 por Mtok, pricing.yaml 2026-11-03) en lugar de GPT-5, que no tiene precio verificado (D-LLM-4)
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
#   csia researcher best-of-n -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
# Escala dev: CPU + Docker en Linux (imagen del toy con numpy) y un LLM real: claude-opus-5-5 como ideador y ejecutor
#   tiempo: estimación: ≤ 30 + 30 ejecuciones × (120 s + 60 s de límite del toy) ≈ 3 h en serie, más la latencia del LLM, que no se estima (la búsqueda es la de la Fig. 4.6)
#   coste:  estimación (--dry-run, cota superior): $61,09 del pool de 30 ideas más los $62,42 de la búsqueda, compartida con la Fig. 4.6, con claude-opus-5-5 ($4/$20 por Mtok)
#   csia researcher search -c configs/researcher/toy_dev.yaml
#   csia researcher best-of-n -c configs/researcher/toy_dev.yaml --set best_of_n.budgets=[10,20,30]
# Escala smoke: CPU (entorno toy, MockLLM, sandbox de subproceso)
#   tiempo: medido: ~2 min en CPU (12 núcleos lógicos, compartida con otros procesos): 18 ideas de best-of-N; la búsqueda se reanuda de la Fig. 4.6 (~2,7 min si no existe)
#   coste:  $0 (MockLLM)
#   csia researcher search --env toy -c configs/researcher/toy_smoke.yaml
#   csia researcher best-of-n -c configs/researcher/toy_smoke.yaml --set best_of_n.budgets=[6,12,18]
#
# Uso: bash scripts/reproduce/fig4_7.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig4_7.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/researcher.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig4_7 "$@"
