#!/usr/bin/env bash
# Fig. B.2: Pares de vecinos a escala 200B: histograma de similitud, Pair-copying y Pair-irrelevance por intervalo
# Fuente: Fig. B.2 (L4964), Ap. B.1.1.
#
# Escala paper: TPU v5p, B200 y CPU, como la Tabla 3.2 a escala 200B; §3.4.2 y Ap. B.1.1
#   tiempo: memoria: la ejecución de 200B (3 × 11K h de TPU v5p, L2366-2367; 2,5K h de B200, L4982; búsqueda de vecinos «155M CPU hours», L4902) más un synthesizer-tuning sobre pares aleatorios (Tabla B.1), sin tiempo citado
#   coste:  estimación: ~$250–360 del juez por intervalo (14 × 1.000 pares × 2 jueces) + ~$138–232 de la Tabla 3.3 + ~$4,7–7,0 de mideval por instantánea; juez de la memoria sin nombre, se usa claude-opus-5-5
#   csia sbp pair-analysis -c configs/sbp/scale200b_paper.yaml
# Escala dev: 1 GPU (H100) con acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: la de la Tabla 3.3 en dev más un synthesizer-tuning sobre pares aleatorios (ablación de la Tabla B.1, que comparte comando); sin cifras citadas
#   coste:  estimación: ~$250–360 del juez por intervalo (14 intervalos × 1.000 pares × 2 jueces; claude-opus-5-5, documentos de ~833 tokens) más el coste de la Tabla 3.3 en dev
#   csia sbp pair-analysis -c configs/sbp/scale200b_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~3 min en CPU sin otra carga (12 núcleos lógicos; pipeline ~2,3 min, juez por intervalo <1 s, ablación de pares aleatorios ~35 s); 10,6 min con la CPU compartida
#   coste:  $0 (MockLLM)
#   csia sbp pair-analysis -c configs/sbp/scale200b_smoke.yaml
#
# Uso: bash scripts/reproduce/figB_2.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figB_2.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/sbp.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figB_2 "$@"
