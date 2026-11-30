#!/usr/bin/env bash
# Tabla 3.2: Comparación con cómputo igualado: SBP y oráculo frente a la línea base de repetición
# Fuente: Tabla 3.2 (L2386), §3.5.1.
#
# Escala paper: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1
#   tiempo: memoria: 3 brazos por escala a 11K / 59K / 265K h de TPU v5p cada uno (L2366-2367), en total ~1,0M h de TPU v5p; síntesis 2,5K + 4,2K + 8,4K h de B200 (L4982-4983); búsqueda de vecinos «155M CPU hours» para 60M documentos (L4902, tal como está impreso; parece una errata, D-SBP-11)
#   coste:  estimación: ~$4,7–7,0 de mideval por instantánea del sintetizador y escala (200 muestras × 3 jueces; juez de la memoria sin nombre, se usa claude-opus-5-5)
#   csia sbp eval -c configs/sbp/scale200b_paper.yaml
#   csia sbp eval -c configs/sbp/scale1t_3b_paper.yaml
#   csia sbp eval -c configs/sbp/scale1t_6b_paper.yaml
# Escala dev: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: ~3 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 3 brazos × 1B tokens) más la síntesis de 375M tokens (sin rendimiento citado para este modelo; ~12,5 h como cota superior con el de la memoria, L4981)
#   coste:  estimación: ~$1,2–1,8 de mideval por instantánea del sintetizador (50 muestras × 3 jueces; claude-opus-5-5)
#   csia sbp eval -c configs/sbp/scale200b_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~2,3 min en CPU sin otra carga (12 núcleos lógicos; suma de las etapas hasta eval, ~1,5 min de síntesis); ~9 min con la CPU compartida
#   coste:  $0 (MockLLM)
#   csia sbp eval -c configs/sbp/scale200b_smoke.yaml
#
# Uso: bash scripts/reproduce/tab3_2.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tab3_2.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tab3_2 "$@"
