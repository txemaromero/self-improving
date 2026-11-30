#!/usr/bin/env bash
# Fig. A.3: Modelo de juguete: Acc(M_t) frente a t (V = 100, p = 0,03)
# Fuente: Fig. A.3 (L4461), §2.7.1 y Ap. A.5.
#
# Escala paper: CPU (los parámetros de la figura: V = 100, p = 0,03, 100.000 pasos)
#   tiempo: medido: ~8 s en CPU (12 núcleos lógicos; las dos variantes)
#   coste:  $0 (sin LLM)
#   csia entigraph theory toy --steps 100000 --bfs-graph M0 --out {work}/toy_M0.json
#   csia entigraph theory toy --steps 100000 --bfs-graph current --out {work}/toy_current.json
# Escala smoke: CPU
#   tiempo: medido: ~3 s en CPU (12 núcleos lógicos; 2.000 pasos, las dos variantes)
#   coste:  $0 (sin LLM)
#   csia entigraph theory toy --steps 2000 --bfs-graph M0 --out {work}/toy_M0.json
#   csia entigraph theory toy --steps 2000 --bfs-graph current --out {work}/toy_current.json
#
# Uso: bash scripts/reproduce/figA_3.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figA_3.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figA_3 "$@"
