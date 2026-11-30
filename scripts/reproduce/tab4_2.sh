#!/usr/bin/env bash
# Tabla 4.2: Ideas de ajuste de hiperparámetros frente a ideas algorítmicas en toda la búsqueda
# Fuente: Tabla 4.2 (L3322), §4.5.4 (L3409–3418).
#
# Escala paper: las seis búsquedas de la Fig. 4.6 (GPU) y el juez (API, sin GPU)
#   tiempo: estimación: las seis búsquedas de la Fig. 4.6 (≈ 11.000 GPU·h, compartidas) y 3.900 llamadas del juez a la API, sin GPU
#   coste:  estimación (--dry-run de analyze): juez ≈ $148,67 sobre las 3.900 ideas previstas (~42 M tokens de entrada), más ≈ $35.619 de las búsquedas, compartidos con la Fig. 4.6. El juez es el ideador de cada búsqueda (D-RES-21): Ninguno de los modelos de la memoria tiene precio verificado (D-LLM-4): Claude-4.5-Sonnet se valora con claude-sonnet-5-5 ($2/$10 por Mtok) y los demás con claude-opus-5-5 ($4/$20), pricing.yaml 2026-11-03; con los ids de la memoria el --dry-run dice «unknown» y el tope en USD rechaza la ejecución hasta añadir sus precios. En GRPO y en nanoGPT con GPT-5 el directorio también guarda el best-of-N de la Fig. 4.3, que analyze clasifica aparte (≤ $9 más)
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher analyze -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher analyze -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher search -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
#   csia researcher analyze -c configs/researcher/nanogpt_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher analyze -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-opus-4-5 --set analysis.reference_model=claude_4_5_opus
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher analyze -c configs/researcher/grpo_paper.yaml --set ideator.llm.model=claude-sonnet-4-5 --set analysis.reference_model=claude_4_5_sonnet
#   csia researcher search -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
#   csia researcher analyze -c configs/researcher/grpo_paper.yaml --set ideator.llm.backend=openai --set ideator.llm.model=gpt-5 --set ideator.llm.api_key_env=OPENAI_API_KEY --set ideator.llm.send_sampling_params=false --set analysis.reference_model=gpt_5
# Escala dev: CPU + Docker en Linux y un LLM real: claude-opus-5-5 como ideador, ejecutor y juez
#   tiempo: estimación: la búsqueda de la Fig. 4.6 (≈ 1,5 h en serie más la latencia del LLM) y 30 llamadas al juez
#   coste:  estimación (--dry-run): juez $0,30 sobre las 30 ideas previstas, más la búsqueda de la Fig. 4.6 ($62,42, compartida), con claude-opus-5-5
#   csia researcher search -c configs/researcher/toy_dev.yaml
#   csia researcher analyze -c configs/researcher/toy_dev.yaml
# Escala smoke: CPU (entorno toy, MockLLM como juez)
#   tiempo: medido: ~17 s en CPU (12 núcleos lógicos, compartida) para analyze sobre las 30 ideas del directorio; la búsqueda se reanuda de la Fig. 4.6 (~2,7 min si no existe)
#   coste:  $0 (MockLLM)
#   csia researcher search --env toy -c configs/researcher/toy_smoke.yaml
#   csia researcher analyze -c configs/researcher/toy_smoke.yaml
#
# Uso: bash scripts/reproduce/tab4_2.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tab4_2.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/researcher.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tab4_2 "$@"
