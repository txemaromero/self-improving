#!/usr/bin/env bash
# Fig. 2.4: Escalado del CPT sintético con EntiGraph y Rephrase: generador GPT-4-Turbo frente a Llama 3.1 8B Instruct
# Fuente: Fig. 2.4 (L1555), §2.5.1.
#
# Escala paper: 8×H100 por punto de la rejilla (Ap. A.2); vLLM con Llama 3.1 8B Instruct para los brazos débiles
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h (EntiGraph con GPT-4-Turbo) + ~79 h (EntiGraph con Llama 3.1, 334M tokens, L1526) + ~5,3 h (Rephrase con Llama 3.1) de CPT; la generación con vLLM y la evaluación no se estiman
#   coste:  el brazo de GPT-4-Turbo usa el corpus publicado, generado con GPT-4-Turbo (D-EG-26): sin coste de síntesis; los brazos con Llama 3.1 8B Instruct no usan API (exigen `--yes`: un modelo local no tiene precio)
#   csia entigraph scale -c configs/entigraph/scale_paper.yaml
#   csia entigraph scale -c configs/entigraph/scale_paper.yaml --set llm.backend=openai_compatible --set llm.base_url=http://localhost:8000/v1 --set llm.model=meta-llama/Llama-3.1-8B-Instruct --set llm.api_key_env=null --set cost.budget_usd=null --set cost.budget_tokens=1000000000 --set synth.method=entigraph --set synth.entigraph.total_tokens=334000000 --set scale.grid_tokens=[100000,300000,1000000,3000000,10000000,30000000,100000000,300000000,334000000] --set run.name=entigraph_scale_llama31
#   csia entigraph scale -c configs/entigraph/rephrase_paper.yaml --set llm.backend=openai_compatible --set llm.base_url=http://localhost:8000/v1 --set llm.model=meta-llama/Llama-3.1-8B-Instruct --set llm.api_key_env=null --set cost.budget_usd=null --set cost.budget_tokens=1000000000 --set scale.grid_tokens=[300000,1000000,3000000,10000000,38000000] --set eval.models=[cpt] --set instruct.enabled=false --set run.name=entigraph_rephrase_llama31
# Escala dev: 1 GPU; Llama 3.1 8B Instruct servido con vLLM (el generador débil de §2.5.1)
#   tiempo: estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 33M tokens); la síntesis con vLLM no se estima
#   coste:  $0 (generador local, sin API)
#   csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]
#   csia entigraph scale -c configs/entigraph/rephrase_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,2000000] --set eval.models=[cpt]
# Escala smoke: CPU
#   tiempo: medido: ~37 min en CPU (12 núcleos lógicos, compartida con otros trabajos): las rejillas de EntiGraph (~27 min) y Rephrase (~9 min) de la Fig. 2.2, que se reutilizan
#   coste:  $0 (MockLLM)
#   csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]
#   csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]
#
# Uso: bash scripts/reproduce/fig2_4.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig2_4.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig2_4 "$@"
