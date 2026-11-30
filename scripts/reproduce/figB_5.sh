#!/usr/bin/env bash
# Fig. B.5: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (6B)
# Fuente: Fig. B.5 (L5173), Ap. B.1.2.
#
# Escala paper: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1
#   tiempo: memoria: 4 preentrenamientos de 265K h de TPU v5p (L2366-2367) + 8,4K h de B200 de síntesis (L4983); búsqueda de vecinos «155M CPU hours» (L4902, tal como está impreso)
#   coste:  estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; claude-opus-5-5)
#   csia sbp eval -c configs/sbp/scale1t_6b_paper.yaml --set pretrain.sweep_synth_tokens=[125000000000,250000000000]
# Escala smoke: CPU
#   tiempo: medido: ~4,5 min en CPU sin otra carga (12 núcleos lógicos; las mismas ejecuciones que la Fig. B.3)
#   coste:  $0 (MockLLM)
#   csia sbp eval -c configs/sbp/scale200b_smoke.yaml
#   csia sbp eval -c configs/sbp/mixture_smoke.yaml
#
# Uso: bash scripts/reproduce/figB_5.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figB_5.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figB_5 "$@"
