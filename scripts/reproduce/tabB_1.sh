#!/usr/bin/env bash
# Tabla B.1: Similitud de embeddings de pares emparejados, aleatorios y generados (SBP y aleatorio)
# Fuente: Tabla B.1 (L5191), Ap. B.1.3.
#
# Escala paper: TPU v5p, B200 y CPU, como la Tabla 3.2 a escala 200B; §3.4.2 y Ap. B.1.1
#   tiempo: memoria: la ejecución de 200B (3 × 11K h de TPU v5p, L2366-2367; 2,5K h de B200, L4982) más un synthesizer-tuning de 3B sobre pares aleatorios y 1.000 generaciones, sin tiempo citado
#   coste:  estimación: la de la Fig. B.2 en paper, con la que comparte comando (la ablación no usa API)
#   csia sbp pair-analysis -c configs/sbp/scale200b_paper.yaml
# Escala dev: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: la de la Tabla 3.3 en dev más un synthesizer-tuning sobre pares aleatorios y 200 generaciones; sin cifras citadas
#   coste:  estimación: la de la Fig. B.2 en dev, con la que comparte comando (la ablación no usa API)
#   csia sbp pair-analysis -c configs/sbp/scale200b_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~3 min en CPU sin otra carga (12 núcleos lógicos; pipeline ~2,3 min y ablación de pares aleatorios ~35 s); 10,6 min con la CPU compartida
#   coste:  $0 (MockLLM)
#   csia sbp pair-analysis -c configs/sbp/scale200b_smoke.yaml
#
# Uso: bash scripts/reproduce/tabB_1.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tabB_1.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tabB_1 "$@"
