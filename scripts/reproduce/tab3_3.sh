#!/usr/bin/env bash
# Tabla 3.3: Calidad de los documentos sintetizados a escala 200B y 1T
# Fuente: Tabla 3.3 (L2564), §3.5.2.
#
# Escala paper: TPU v5p (preentrenamiento), B200 (síntesis con vLLM) y CPU (búsqueda de vecinos); §3.4.2 y Ap. B.1.1
#   tiempo: memoria: lo mismo que la Tabla 3.2 (~1,0M h de TPU v5p, 15,1K h de B200; L2366-2367 y L4982-4983), con la que comparte ejecuciones; los jueces no tienen tiempo citado
#   coste:  estimación: ~$138–232 de jueces de calidad por escala (1.000 + 1.000 × 2 + 10.000 sintéticos y 1.000 + 10.000 reales; §3.5.2) y ~$4,7–7,0 de mideval por instantánea; en total ~$430–720 para las tres escalas; juez de la memoria sin nombre, se usa claude-opus-5-5 (60 tokens de salida o el tope de 256)
#   csia sbp run -c configs/sbp/scale200b_paper.yaml
#   csia sbp run -c configs/sbp/scale1t_3b_paper.yaml
#   csia sbp run -c configs/sbp/scale1t_6b_paper.yaml
# Escala dev: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: ~3 h de preentrenamiento (6·N·D al 40 % de MFU en H100: N ≈ 236M, 3 brazos × 1B tokens) más la síntesis de 375M tokens (~12,5 h como cota superior con el rendimiento de la memoria, L4981)
#   coste:  estimación: ~$11–18 de jueces de calidad (200 + 200 × 2 + 500 sintéticos y 200 + 500 reales) y ~$1,2–1,8 de mideval por instantánea; claude-opus-5-5
#   csia sbp run -c configs/sbp/scale200b_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~2,3 min en CPU sin otra carga (12 núcleos lógicos; pipeline completo, 1–3 s de análisis con jueces simulados); ~9 min con la CPU compartida
#   coste:  $0 (MockLLM)
#   csia sbp run -c configs/sbp/scale200b_smoke.yaml
#
# Uso: bash scripts/reproduce/tab3_3.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tab3_3.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tab3_3 "$@"
