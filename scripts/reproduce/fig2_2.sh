#!/usr/bin/env bash
# Fig. 2.2: Precisión en QuALITY frente al número de tokens sintéticos (EntiGraph CPT hasta 455M)
# Fuente: Fig. 2.2 (L1396), §2.4.2.
#
# Escala paper: 8×H100 por punto de la rejilla (Ap. A.2, L4003); scale_paper.yaml reparte la rejilla con Slurm
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): rejilla de EntiGraph ~91 h (1,99B tokens de CPT; el punto de 455M ~46 h con el 10 % de replay, 41 h según la memoria sin contarlo), rejilla de Rephrase ~5,3 h y Raw CPT 0,3 h; sin la evaluación
#   coste:  la rejilla de EntiGraph usa el corpus publicado de 455M (D-EG-26): sin coste de síntesis (generarlo de nuevo con quality_paper.yaml: ~$5.750 con claude-sonnet-5-5 en lugar de gpt-4-turbo, D-LLM-4); ~$590 por los 38M de Rephrase con claude-sonnet-5-5; Raw CPT no usa LLM
#   csia entigraph scale -c configs/entigraph/scale_paper.yaml
#   csia entigraph scale -c configs/entigraph/rephrase_paper.yaml --set scale.grid_tokens=[300000,1000000,3000000,10000000,38000000] --set eval.models=[cpt] --set instruct.enabled=false
#   csia entigraph run -c configs/entigraph/raw_paper.yaml
# Escala dev: 1 GPU; Llama 3.1 8B Instruct servido con vLLM como generador (quality_dev.yaml)
#   tiempo: estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU; N = 0,5B de Qwen2.5-0.5B; D ≈ 34M tokens de las dos rejillas y Raw CPT, según `entigraph scale --dry-run`); la síntesis con vLLM y la evaluación no se estiman
#   coste:  $0 (generador local, sin API)
#   csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]
#   csia entigraph scale -c configs/entigraph/rephrase_dev.yaml --set scale.grid_tokens=[100000,300000,1000000,2000000] --set eval.models=[cpt]
#   csia entigraph run -c configs/entigraph/raw_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~43 min en CPU (12 núcleos lógicos, compartida con otros trabajos): rejilla de EntiGraph de 7 puntos ~27 min, de Rephrase ~9 min y Raw CPT ~7 min
#   coste:  $0 (MockLLM)
#   csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]
#   csia entigraph scale -c configs/entigraph/rephrase_smoke.yaml --set scale.grid_tokens=[500,1000,2000] --set eval.models=[cpt]
#   csia entigraph run -c configs/entigraph/raw_smoke.yaml
#
# Uso: bash scripts/reproduce/fig2_2.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig2_2.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig2_2 "$@"
