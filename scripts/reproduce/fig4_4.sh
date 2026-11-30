#!/usr/bin/env bash
# Fig. 4.4: Escalado en test de s1-32B: exactitud frente a tokens de pensamiento con budget forcing
# Fuente: Fig. 4.4 (L3124), §4.4.
#
# Escala paper: 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8)
#   tiempo: la ejecución de la Tabla 3.1 (paper): SFT de 26 min en 16×H100 (L1996) y evaluación estimada en ≈ 13 min en 8×H100 bf16 (~38M tokens a 2·N FLOPs por token al 40 % de MFU; cota inferior, float32 en la memoria)
#   coste:  ≈ $1,6, estimación: la de la Tabla 3.1, que comparte la ejecución (extractor del voto mayoritario con claude-haiku-5-5 en lugar de gpt-4o-mini)
#   csia s1 run -c configs/s1/s1k_paper.yaml
# Escala dev: 1 GPU (Qwen2.5-1.5B-Instruct, vLLM en float32); acceso a Hugging Face (D-ENV-2)
#   tiempo: la ejecución de la Tabla 3.1 (dev): estimación ≈ 10 min de SFT y ≤ 8 min de evaluación en 1×H100
#   coste:  $0 (s1K publicado: sin LLM de pago)
#   csia s1 run -c configs/s1/s1k_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~1,4 min en CPU si hace la ejecución; si la Tabla 3.1 ya la hizo, solo se reanuda (unos segundos)
#   coste:  $0 (MockLLM)
#   csia s1 run -c configs/s1/s1k_smoke.yaml
#
# Uso: bash scripts/reproduce/fig4_4.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig4_4.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/s1.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig4_4 "$@"
