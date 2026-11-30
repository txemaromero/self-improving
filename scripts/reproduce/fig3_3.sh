#!/usr/bin/env bash
# Fig. 3.3: Dinámica de entrenamiento a escala 200B
# Fuente: Fig. 3.3 (L2450), §3.5.1.
#
# Escala paper: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1
#   tiempo: memoria: 3 × 11K h de TPU v5p (baseline, oráculo y SBP; L2366-2367) + 2,5K h de B200 de síntesis (L4982) + la búsqueda de vecinos («155M CPU hours», L4902, tal como está impreso); el synthesizer-tuning y la evaluación de las instantáneas no se citan
#   coste:  estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador (200 muestras × 3 jueces; juez de la memoria sin nombre, se usa claude-opus-5-5; 60 tokens de salida o el tope de 256)
#   csia sbp eval -c configs/sbp/scale200b_paper.yaml
# Escala dev: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: ~3 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 3 brazos × 1B tokens) más la síntesis de 375M tokens, para la que no hay rendimiento citado con este modelo (con el de la memoria, 8,3K tokens/s por B200 con 3B, L4981, ~12,5 h como cota superior)
#   coste:  estimación: ~$1,2–1,8 de mideval por instantánea del sintetizador (50 muestras × 3 jueces; claude-opus-5-5)
#   csia sbp eval -c configs/sbp/scale200b_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~2,3 min en CPU sin otra carga (12 núcleos lógicos; suma de las etapas hasta eval, ~1,5 min de síntesis); ~9 min con la CPU compartida
#   coste:  $0 (MockLLM)
#   csia sbp eval -c configs/sbp/scale200b_smoke.yaml
#
# Uso: bash scripts/reproduce/fig3_3.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig3_3.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig3_3 "$@"
