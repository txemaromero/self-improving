#!/usr/bin/env bash
# Fig. 4.5: Escalado secuencial (budget forcing con «Wait») y paralelo (voto mayoritario)
# Fuente: Fig. 4.5 (L3172), §4.4.2.
#
# Escala paper: 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8)
#   tiempo: la ejecución de la Tabla 3.1 (paper): SFT de 26 min en 16×H100 (L1996) y evaluación estimada en ≈ 13 min en 8×H100 bf16, de los que el voto mayoritario (8,2M tokens, Fig. 4.5b) es ~3 min (cota inferior, float32 en la memoria)
#   coste:  ≈ $1,6, estimación: extractor gpt-4o-mini (D-S1-15) sobre ≤ 12.672 muestras de GPQA sin letra extraíble por reglas; con claude-haiku-5-5 en su lugar, porque gpt-4o-mini no tiene precio verificado ($8 de cota si cada respuesta agotara max_tokens)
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
# Uso: bash scripts/reproduce/fig4_5.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig4_5.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/s1.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig4_5 "$@"
