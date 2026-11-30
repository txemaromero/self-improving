#!/usr/bin/env bash
# Fig. 2.5: Escalado de EntiGraph CPT en Coursera Exam QA
# Fuente: Fig. 2.5 (L1667), §2.5.3.
#
# Escala paper: 8×H100 (Ap. A.2, L4003)
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~6,4 h de CPT para la rejilla de EntiGraph y ~2,2 h para Rephrase; sin la evaluación
#   coste:  estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4), con 15 transcripciones de 124K tokens en total (L1638): ~$455 por los 32M tokens de EntiGraph y ~$400 por los 22M de Rephrase (L1648)
#   csia entigraph scale -c configs/entigraph/coursera_paper.yaml --set scale.grid_tokens=[1000000,2000000,4000000,8000000,16000000,32000000] --set eval.models=[cpt] --set instruct.enabled=false
#   csia entigraph run -c configs/entigraph/coursera_paper.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=22000000 --set eval.models=[cpt] --set instruct.enabled=false --set run.name=entigraph_coursera_rephrase
# Escala dev: 1 GPU; Llama 3.1 8B Instruct servido con vLLM; descarga Coursera de GitHub (D-EG-11)
#   tiempo: estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 25M tokens); la síntesis con vLLM no se estima
#   coste:  $0 (generador local, sin API)
#   csia entigraph scale -c configs/entigraph/coursera_dev.yaml --set scale.grid_tokens=[300000,1000000,3000000,5000000] --set eval.models=[cpt]
#   csia entigraph run -c configs/entigraph/coursera_dev.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=2000000 --set eval.models=[cpt] --set run.name=entigraph_coursera_rephrase
# Escala smoke: CPU
#   tiempo: medido: ~11 min en CPU (12 núcleos lógicos, compartida con otros trabajos): rejilla de EntiGraph ~7,4 min y Rephrase ~3,9 min
#   coste:  $0 (MockLLM)
#   csia entigraph scale -c configs/entigraph/coursera_smoke.yaml --set scale.grid_tokens=[2000,6000,12000] --set eval.models=[cpt]
#   csia entigraph run -c configs/entigraph/coursera_smoke.yaml --set synth.method=rephrase --set synth.rephrase.total_tokens=2000 --set eval.models=[cpt] --set run.name=entigraph_coursera_rephrase
#
# Uso: bash scripts/reproduce/fig2_5.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig2_5.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig2_5 "$@"
