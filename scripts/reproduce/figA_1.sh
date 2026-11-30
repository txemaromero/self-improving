#!/usr/bin/env bash
# Fig. A.1: Histogramas de los 265 artículos de QuALITY: tokens del artículo, entidades extraídas y tokens de EntiGraph
# Fuente: Fig. A.1 (L3969), Ap. A.1.
#
# Escala paper: solo API (sin GPU)
#   tiempo: la memoria no da la duración de la síntesis; no se estima
#   coste:  estimación con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4): ~$5.750 por los 455M tokens (la misma síntesis que la Tabla 2.3)
#   csia entigraph synth -c configs/entigraph/quality_paper.yaml
# Escala dev: 1 GPU; Llama 3.1 8B Instruct servido con vLLM
#   tiempo: la síntesis con vLLM no se estima (la memoria no da su duración)
#   coste:  $0 (generador local, sin API)
#   csia entigraph synth -c configs/entigraph/quality_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~25 s en CPU (12 núcleos lógicos, compartida con otros trabajos): solo data + synth; reutiliza la síntesis de la Tabla 2.3 si ya corrió
#   coste:  $0 (MockLLM)
#   csia entigraph synth -c configs/entigraph/quality_smoke.yaml
#
# Uso: bash scripts/reproduce/figA_1.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figA_1.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figA_1 "$@"
