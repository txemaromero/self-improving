#!/usr/bin/env bash
# Fig. B.3: Rendimiento de SBP frente a los tokens sintéticos a escala 200B
# Fuente: Fig. B.3 (L5061), Ap. B.1.2.
#
# Escala paper: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1
#   tiempo: memoria: 8 preentrenamientos de 11K h de TPU v5p (3 de la ejecución principal, compartida con la Tabla 3.2, y 5 de la de mezcla; L2366-2367) + 2,5K h de B200 de síntesis (L4982) y, estimado con el rendimiento citado de 8,3K tokens/s (L4981), ~3,3K h de B200 para los 100B de la mezcla
#   coste:  estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador y ejecución (200 muestras × 3 jueces; claude-opus-5-5)
#   csia sbp eval -c configs/sbp/scale200b_paper.yaml
#   csia sbp eval -c configs/sbp/mixture_paper.yaml
# Escala dev: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: ~6 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 6 brazos × 1B tokens) más la síntesis de 500M tokens (~16,7 h como cota superior con el rendimiento de la memoria, L4981)
#   coste:  estimación: ~$1,2–1,8 de mideval por instantánea del sintetizador (50 muestras × 3 jueces; claude-opus-5-5)
#   csia sbp eval -c configs/sbp/scale200b_dev.yaml --set pretrain.sweep_synth_tokens=[125000000,250000000,500000000]
# Escala smoke: CPU
#   tiempo: medido: ~4,5 min en CPU sin otra carga (12 núcleos lógicos; ~2,3 min de la ejecución principal y ~2,2 min de la de mezcla, ambas hasta eval)
#   coste:  $0 (MockLLM)
#   csia sbp eval -c configs/sbp/scale200b_smoke.yaml
#   csia sbp eval -c configs/sbp/mixture_smoke.yaml
#
# Uso: bash scripts/reproduce/figB_3.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figB_3.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figB_3 "$@"
