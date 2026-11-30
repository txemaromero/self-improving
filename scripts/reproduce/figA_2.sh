#!/usr/bin/env bash
# Fig. A.2: Precisión en QuALITY frente a tokens sintéticos: EntiGraph CPT, Rephrase CPT y QA SFT
# Fuente: Fig. A.2 (L4060), Ap. A.3.
#
# Escala paper: 8×H100 por punto de la rejilla (Ap. A.2); Slurm para la rejilla de EntiGraph
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h (EntiGraph) + ~5,3 h (Rephrase) + ~4,3 h (QA SFT) de CPT; sin la evaluación
#   coste:  memoria: más de $5K por los 28M tokens de QA SFT con GPT-4-Turbo (Ap. A.3, L4073). Estimación con claude-sonnet-5-5 (D-LLM-4): $0 de síntesis de EntiGraph (corpus publicado, D-EG-26) + ~$590 (Rephrase) + ~$420 (QA SFT; el estimador supone salidas de `max_tokens` y las respuestas de QA son cortas, así que lo subestima)
#   csia entigraph scale -c configs/entigraph/scale_paper.yaml
#   csia entigraph scale -c configs/entigraph/rephrase_paper.yaml --set scale.grid_tokens=[300000,1000000,3000000,10000000,38000000] --set eval.models=[cpt] --set instruct.enabled=false
#   csia entigraph scale -c configs/entigraph/qa_sft_paper.yaml --set scale.grid_tokens=[300000,1000000,3000000,10000000,28000000] --set eval.models=[cpt] --set instruct.enabled=false
# Escala dev: 1 GPU; Llama 3.1 8B Instruct servido con vLLM
#   tiempo: estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 40M tokens); la síntesis con vLLM no se estima
#   coste:  $0 (generador local, sin API)
#   csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]
#   csia entigraph scale -c configs/entigraph/rephrase_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,2000000] --set eval.models=[cpt]
#   csia entigraph scale -c configs/entigraph/qa_sft_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,1500000] --set eval.models=[cpt]
# Escala smoke: CPU
#   tiempo: medido: ~46 min en CPU (12 núcleos lógicos, compartida con otros trabajos): las rejillas de la Fig. 2.2 (~27 + 9 min) y la de QA SFT (~9,5 min)
#   coste:  $0 (MockLLM)
#   csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]
#   csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]
#   csia entigraph scale -c configs/entigraph/qa_sft_smoke.yaml --set scale.grid_tokens=[500,1000,1500] --set eval.models=[cpt]
#
# Uso: bash scripts/reproduce/figA_2.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figA_2.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figA_2 "$@"
