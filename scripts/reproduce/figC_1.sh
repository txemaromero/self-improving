#!/usr/bin/env bash
# Fig. C.1: RL desde la recompensa de ejecución: recompensa media y máxima por época
# Fuente: Fig. C.1 (L7108), App. C.2 (L7067–7175).
#
# Escala paper: Qwen3-30B-A3B entrenado con Tinker (L7116, L7150–7151) y 256 GPU (GRPO) o 1.024 GPU (nanoGPT) en paralelo para las recompensas de cada lote (L7130–7134)
#   tiempo: estimación (cota superior, D-REP-2): GRPO 40 épocas × 256 rollouts × 2 h × 1 GPU = 20.480 GPU·h; nanoGPT 68 × 128 × 25 min × 8 H100 ≈ 29.013 GPU·h; total ≈ 49.500 GPU·h (épocas de la Fig. C.1, grupos de L7128–7134). Con las 256 y 1.024 GPU en paralelo de la memoria, cada época dura al menos una ejecución: ≥ 80 h (GRPO) y ≥ 28 h (nanoGPT) de reloj, más el muestreo, la implementación, la evaluación y la actualización de la política
#   coste:  estimación (--dry-run, cota superior): ejecutor ≈ $208.163 (GRPO $115.319 por 10.240 ejecuciones; nanoGPT $92.844 por 8.704) con claude-opus-5-5 ($4/$20 por Mtok), el ejecutor por defecto de las configs, porque la memoria no dice cuál usa el RL (D-RES-13). Tinker (entrenamiento y muestreo de Qwen3-30B-A3B) no se valora
#   csia researcher rl -c configs/researcher/grpo_paper.yaml
#   csia researcher rl -c configs/researcher/nanogpt_paper.yaml
# Escala dev: CPU + Docker en Linux y un LLM real (claude-opus-5-5) como ejecutor; la política es la simulada (rl.backend = mock)
#   tiempo: estimación: 5 épocas × 8 rollouts = 40 ejecuciones × (120 s + 60 s de límite del toy) ≈ 2 h en serie, más la latencia del LLM, que no se estima
#   coste:  estimación (--dry-run, cota superior): $80,38 de ejecutor con claude-opus-5-5 ($4/$20 por Mtok); el --dry-run añade $0,40 de juez que rl no usa; la config fija un tope de $20
#   csia researcher rl -c configs/researcher/toy_dev.yaml --set rl.group_size=8 --set rl.epochs=5
# Escala smoke: CPU (entorno toy, política simulada sobre el catálogo del mock, sandbox de subproceso)
#   tiempo: medido: ~34 s en CPU (12 núcleos lógicos, compartida; 3 épocas × 8 rollouts)
#   coste:  $0 (MockLLM)
#   csia researcher rl -c configs/researcher/toy_smoke.yaml
#
# Uso: bash scripts/reproduce/figC_1.sh [--scale smoke|dev|paper] [--dry-run] [--yes]
#   (por defecto, smoke). El resultado queda en reports/<escala>/figC_1.{md,json,png}.
# Generado por `csia reproduce docs` desde src/csia/reproduce/results/researcher.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${CSIA:-}" ]; then
  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi
fi
exec $CSIA reproduce run figC_1 "$@"
