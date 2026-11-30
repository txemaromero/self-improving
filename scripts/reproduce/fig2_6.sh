#!/usr/bin/env bash
# Fig. 2.6: Ajuste de mezcla de exponenciales (Ec. 2.2) a la tendencia de escalado de EntiGraph CPT
# Fuente: Fig. 2.6 (L1829), §2.7.3 y Ap. A.5.1.
#
# Escala paper: 8×H100 por punto de la rejilla (Ap. A.2); Slurm (scale_paper.yaml)
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): ~91 h de CPT para los 9 puntos (1,99B tokens); sin la evaluación
#   coste:  sin coste de síntesis: la rejilla usa el corpus publicado de 455M (D-EG-26)
#   csia entigraph scale -c configs/entigraph/scale_paper.yaml
# Escala dev: 1 GPU; Llama 3.1 8B Instruct servido con vLLM (quality_dev.yaml)
#   tiempo: estimación: < 10 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B, D ≈ 26M tokens); la síntesis con vLLM no se estima
#   coste:  $0 (generador local, sin API)
#   csia entigraph scale -c configs/entigraph/scale_dev.yaml --set scale.grid_tokens=[100000,200000,300000,1000000,2000000,3000000,5000000]
# Escala smoke: CPU
#   tiempo: medido: ~27 min en CPU (12 núcleos lógicos, compartida con otros trabajos): la rejilla de 7 puntos de la Fig. 2.2, que se reutiliza
#   coste:  $0 (MockLLM)
#   csia entigraph scale -c configs/entigraph/scale_smoke.yaml --set scale.grid_tokens=[1000,2000,3000,4500,6000,9000,12000]
#
# Uso: bash scripts/reproduce/fig2_6.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig2_6.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig2_6 "$@"
