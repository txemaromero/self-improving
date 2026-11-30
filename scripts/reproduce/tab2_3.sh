#!/usr/bin/env bash
# Tabla 2.3: Porcentaje de n-gramas de los documentos sintéticos que coinciden con los del documento fuente
# Fuente: Tabla 2.3 (L1613), §2.5.2.
#
# Escala paper: 8×H100 (Ap. A.2, L4003)
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria) + 11 h de instruct (quality_paper entrena EntiGraph Instruct, §2.4.3) y Rephrase CPT ~3,9 h; la tabla solo necesita la síntesis y el análisis, pero `entigraph run` entrena antes
#   coste:  estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4): ~$5.750 (EntiGraph, 455M) + ~$590 (Rephrase, 38M)
#   csia entigraph run -c configs/entigraph/quality_paper.yaml
#   csia entigraph run -c configs/entigraph/rephrase_paper.yaml
# Escala dev: 1 GPU; Llama 3.1 8B Instruct servido con vLLM
#   tiempo: estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B); la síntesis con vLLM y la evaluación no se estiman
#   coste:  $0 (generador local, sin API)
#   csia entigraph run -c configs/entigraph/quality_dev.yaml
#   csia entigraph run -c configs/entigraph/rephrase_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~11 min en CPU (12 núcleos lógicos, compartida con otros trabajos): ~4,3 min EntiGraph y ~6,4 min Rephrase
#   coste:  $0 (MockLLM)
#   csia entigraph run -c configs/entigraph/quality_smoke.yaml
#   csia entigraph run -c configs/entigraph/rephrase_smoke.yaml
#
# Uso: bash scripts/reproduce/tab2_3.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tab2_3.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tab2_3 "$@"
