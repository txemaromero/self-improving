#!/usr/bin/env bash
# Fig. B.4: Rendimiento de SBP frente a los tokens sintéticos a escala 1T (3B)
# Fuente: Fig. B.4 (L5115), Ap. B.1.2.
#
# Escala paper: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1
#   tiempo: memoria: 4 preentrenamientos de 59K h de TPU v5p (L2366-2367) y, estimado con el rendimiento citado de 8,3K tokens/s por B200 (L4981), ~8,4K h de B200 para sintetizar 250B (la memoria da 4,2K h para 125B, L4983); búsqueda de vecinos «155M CPU hours» (L4902, tal como está impreso)
#   coste:  estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; claude-opus-5-5)
#   csia sbp eval -c configs/sbp/scale1t_3b_paper.yaml --set pretrain.sweep_synth_tokens=[125000000000,250000000000]
# Escala smoke: CPU
#   tiempo: medido: ~4,5 min en CPU sin otra carga (12 núcleos lógicos; las mismas ejecuciones que la Fig. B.3)
#   coste:  $0 (MockLLM)
#   csia sbp eval -c configs/sbp/scale200b_smoke.yaml
#   csia sbp eval -c configs/sbp/mixture_smoke.yaml
#
# Uso: bash scripts/reproduce/figB_4.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figB_4.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figB_4 "$@"
