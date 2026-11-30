#!/usr/bin/env bash
# Fig. 2.3: Resúmenes de libro cerrado: afirmaciones falsas frente a afirmaciones salientes, relativas al resumen humano
# Fuente: Fig. 2.3 (L1473), §2.4.3 y Ap. A.7.2.
#
# Escala paper: 8×H100 (Ap. A.2, L4003)
#   tiempo: estimación a 6090 tok/s (Ap. A.2, L4003–4007): EntiGraph CPT ~46 h (41 h según la memoria) + 11 h de instruct (250M tokens, L3996) y Raw CPT 0,3 h + 11 h de instruct; sin la evaluación
#   coste:  sin coste de síntesis (corpus publicado de EntiGraph, D-EG-26); ~$16 por resumidor para el juez GPT-4 (Ap. A.7.2; 675 peticiones con 75 artículos), estimado con claude-sonnet-5-5 en lugar de gpt-4-turbo (D-LLM-4)
#   csia entigraph run -c configs/entigraph/summarization_paper.yaml
#   csia entigraph run -c configs/entigraph/summarization_paper.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw
# Escala dev: 1 GPU; generador Llama 3.1 8B Instruct con vLLM; juez por la API de Anthropic
#   tiempo: estimación: < 1 h de CPT e instruct en 1 H100 (6·N·D al 40 % de MFU, N = 0,5B); el juez y la síntesis no se estiman
#   coste:  estimación del juez claude-opus-5-5 (summarization_dev.yaml): ≤ ~$33 por resumidor si los 75 artículos con resumen de sQuALITY entran (675 peticiones, ~3,2M + ~1,0M tokens; con `max_articles: 50` serán menos); tope de $50 por ejecución (`cost.budget_usd`)
#   csia entigraph run -c configs/entigraph/summarization_dev.yaml
#   csia entigraph run -c configs/entigraph/summarization_dev.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw
# Escala smoke: CPU
#   tiempo: medido: ~1,6 min en CPU (12 núcleos lógicos, compartida con otros trabajos): ~46 s EntiGraph Instruct y ~52 s Raw Instruct
#   coste:  $0 (MockLLM, también el juez)
#   csia entigraph run -c configs/entigraph/summarization_smoke.yaml
#   csia entigraph run -c configs/entigraph/summarization_smoke.yaml --set synth.method=raw --set cpt.budget.value=4 --set analysis.lexical=false --set analysis.factuality_export=false --set run.name=entigraph_summarization_raw
#
# Uso: bash scripts/reproduce/fig2_3.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/fig2_3.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/entigraph.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run fig2_3 "$@"
