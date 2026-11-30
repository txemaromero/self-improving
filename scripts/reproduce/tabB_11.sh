#!/usr/bin/env bash
# Tabla B.11: Ablaciones de datos de s1K: 1K-random, 1K-diverse, 1K-longest y 59K-full frente a s1K
# Fuente: Tabla B.11 (L5745), Ap. B.4.3.
#
# Escala paper: 16×H100 para los SFT (59K-full: 394 H100·h, L5782); 8×H100 con vLLM para la evaluación
#   tiempo: SFT: 4 × 7 H100·h para s1K y las tres selecciones de 1K (L5782, mismos hiperparámetros, L5989) + 394 H100·h para 59K-full (L5782) ≈ 422 H100·h (~26 h en 16×H100). Evaluación sin forzar, estimación: 5 modelos × 728 preguntas ≈ 13M tokens (longitudes de la Fig. 4.4) a 2·N FLOPs por token al 40 % de MFU en 8×H100 bf16 ≈ 5 min, cota inferior (float32 en la memoria, App. C.3)
#   coste:  ≈ $0 con el pool publicado de 59K, que trae trazas, notas y dominios (D-S1-14, D-S1-22), y sin voto mayoritario. Regenerar notas y dominios como la memoria (Claude 3.5 Sonnet, sin precio verificado) costaría ≈ $2.600 con claude-sonnet-5-5 en su lugar
#   csia s1 run -c configs/s1/ablations_paper.yaml
# Escala dev: 1 GPU (Qwen2.5-1.5B-Instruct, vLLM en float32); acceso a Hugging Face (D-ENV-2)
#   tiempo: estimación: SFT ≈ 7,5 h en 1×H100 bf16 al 40 % de MFU (6·N·D con N = 1,5B: 59K-full ≈ 59.029 × 3,6K tokens × 5 épocas ≈ 1,1B tokens, Tabla B.13 L5856, ≈ 7 h, más ≤ 10 min por cada selección de 1K) y evaluación sin forzar ≤ 8 min (2·N FLOPs por token)
#   coste:  $0 (configs con LLM `mock` por defecto; el pool publicado trae las notas, D-S1-22)
#   csia s1 run -c configs/s1/ablations_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~5,5 min en CPU (12 núcleos lógicos) desde cero; casi todo es el SFT de 15 épocas de las cinco selecciones (D-S1-24)
#   coste:  $0 (MockLLM)
#   csia s1 run -c configs/s1/ablations_smoke.yaml --set "select.ablations=[s1k, random, diverse, longest, full]" --set "eval.models=[s1k, random, diverse, longest, full]"
#
# Uso: bash scripts/reproduce/tabB_11.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tabB_11.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/s1.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tabB_11 "$@"
