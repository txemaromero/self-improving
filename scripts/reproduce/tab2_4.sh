#!/usr/bin/env bash
# Tabla 2.4: QA en QuALITY con RAG de libro abierto: precisión y Recall@8
# Fuente: Tabla 2.4 (L1682), §2.6 y Ap. A.4.
#
# Escala paper: 8×H100 (Ap. A.2, L4003); API de OpenAI (embeddings) y Cohere (rerank)
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria); la evaluación RAG no se estima
#   coste:  sin coste de síntesis (corpus publicado de EntiGraph, D-EG-26); ~4,5M tokens de text-embedding-3-large y ~13.500 búsquedas de rerank-english-v3.0 (K = 128, 3 tamaños de chunk), sin precio en pricing.yaml
#   csia entigraph run -c configs/entigraph/rag_paper.yaml
# Escala dev: 1 GPU; embedder y reranker locales (extra [rag]); Llama 3.1 8B Instruct con vLLM
#   tiempo: estimación: < 15 min de CPT en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B); la síntesis y la evaluación no se estiman
#   coste:  $0 (modelos locales)
#   csia entigraph run -c configs/entigraph/rag_dev.yaml
# Escala smoke: CPU
#   tiempo: medido: ~5,5 min en CPU (12 núcleos lógicos, compartida con otros trabajos)
#   coste:  $0 (embedder de hashing y reranker léxico)
#   csia entigraph run -c configs/entigraph/rag_smoke.yaml
#
# Uso: bash scripts/reproduce/tab2_4.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/tab2_4.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run tab2_4 "$@"
