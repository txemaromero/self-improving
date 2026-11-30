#!/usr/bin/env bash
# Tabla 3.1: s1-32B frente a otros modelos de razonamiento en AIME24, MATH500 y GPQA Diamond
# Fuente: Tabla 3.1 (L1998), §3.1.
#
# Escala paper: 16×H100 para el SFT (L1996); 8×H100 con vLLM para la evaluación (tensor_parallel_size 8)
#   tiempo: SFT de s1-32B: 26 min en 16×H100 con FSDP (L1996; 7 H100·h, L5782). Evaluación, estimación: la ejecución compartida con las Fig. 4.4 y 4.5 genera ~38M tokens (10 ajustes × 728 preguntas × 2 modelos con las longitudes de las Fig. 4.4/4.5, más 8,2M del voto mayoritario de la Fig. 4.5b); a 2·N FLOPs por token (N = 32,5B) al 40 % de MFU en 8×H100 bf16, ≈ 13 min. Es una cota inferior: la memoria evalúa en float32 (App. C.3, L7189)
#   coste:  ≈ $1,6, estimación. El pool publicado de 59K ya trae trazas, notas y dominios (D-S1-14, D-S1-22), así que solo se paga el extractor gpt-4o-mini del voto mayoritario (D-S1-15): ≤ 198 × 64 = 12.672 llamadas de ~1.250 tokens. gpt-4o-mini no tiene precio verificado: con claude-haiku-5-5 en su lugar, ≈ $1,6 ($8 si cada respuesta agotara max_tokens = 1.024). Regenerar notas y dominios como la memoria (Claude 3.5 Sonnet, sin precio verificado) costaría ≈ $2.600 con claude-sonnet-5-5 en su lugar
#   csia s1 run -c configs/s1/s1k_paper.yaml
# Escala dev: 1 GPU (Qwen2.5-1.5B-Instruct, vLLM en float32); acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: SFT ≈ 10 min (6·N·D con N = 1,5B y D = 4,7M tokens de s1K, Tabla B.12 L5822, × 5 épocas) y evaluación ≤ 8 min (2·N FLOPs por token, ≤ 56M tokens con el tope de pensamiento de 12.000 de s1k_dev.yaml), en 1×H100 bf16 al 40 % de MFU
#   coste:  $0 (s1K publicado: sin LLM de pago)
#   csia s1 run -c configs/s1/s1k_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~1,4 min en CPU (12 núcleos lógicos) desde cero, con 15 épocas de SFT (D-S1-24)
#   coste:  $0 (MockLLM)
#   csia s1 run -c configs/s1/s1k_smoke.yaml
#
# Uso: bash scripts/reproduce/tab3_1.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tab3_1.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/s1.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tab3_1 "$@"
