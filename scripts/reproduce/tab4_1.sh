#!/usr/bin/env bash
# Tabla 4.1: Resultados principales: línea base, búsqueda guiada por ejecución y mejor experto humano
# Fuente: Tabla 4.1 (L2886), §4.1 (L2873–2877) y §4.5.2 (L3343–3372).
#
# Escala paper: GRPO: 1 GPU por idea; nanoGPT: 8×H100 por idea (L2957, L7130–7132); el tiempo hasta 3,28 se mide en 8×H100 (L3354–3357)
#   tiempo: estimación (cota superior, D-REP-2): las seis búsquedas de la Fig. 4.6, ≈ 11.000 GPU·h; las dos líneas base, 2 h × 1 GPU (GRPO) + 25 min × 8 H100 (nanoGPT) ≈ 5,3 GPU·h; y el tiempo hasta 3,28 de la mejor solución y de la línea base: ≤ 2 × 60 min de entrenamiento sin tope (N-7) × 8 H100 = 16 GPU·h, más la evaluación por bisección
#   coste:  estimación (--dry-run, cota superior): ≈ $35.619 de las búsquedas, compartidos con la Fig. 4.6 (mismas sustituciones de precio); el tiempo hasta 3,28 no usa LLM
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
#   csia researcher baseline -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher baseline -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher time-to-target --of baseline -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher time-to-target --of best -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
# Escala dev: CPU + Docker en Linux (imagen del toy con numpy) y un LLM real: claude-opus-5-5
#   tiempo: estimación: la búsqueda de la Fig. 4.6 (≈ 1,5 h en serie más la latencia del LLM)
#   coste:  estimación (--dry-run, cota superior): $62,42 con claude-opus-5-5, compartidos con la Fig. 4.6
#   csia researcher search -c configs/researcher/toy_dev.yaml
#   csia researcher baseline -c configs/researcher/toy_dev.yaml
# Escala smoke: CPU (entorno toy, MockLLM, sandbox de subproceso)
#   tiempo: medido: ~2,5 min en CPU (12 núcleos lógicos): la línea base del toy (`researcher baseline`) y la búsqueda, que se reanuda de la Fig. 4.6
#   coste:  $0 (MockLLM)
#   csia researcher search --env toy -c configs/researcher/toy_smoke.yaml
#   csia researcher baseline --env toy -c configs/researcher/toy_smoke.yaml
#
# Uso: bash scripts/reproduce/tab4_1.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tab4_1.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/researcher.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tab4_1 "$@"
