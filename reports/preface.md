## Alcance

- **Máquina.** Windows 11, CPU de 12 núcleos lógicos y 16 GB de RAM, sin GPU. Hugging Face es inaccesible desde esta red (DECISIONS D-ENV-2) y no hay claves de API de LLM.
- **Escala `dev`: no ejecutada.** La especificación inicial pide una ejecución `dev` de al menos un experimento por módulo «si hay GPU», y aquí no la hay (D-REP-4).
- **Escala `smoke`: todos los resultados.** Usa modelos diminutos, datos de prueba y `MockLLM`. Sus cifras demuestran que cada tabla y figura se construye de punta a punta a partir de ejecuciones reales del código; **no** reproducen los números de la memoria.
- **Escala `paper`: solo los resultados que necesitan nada más que CPU** (la teoría del Cap. 2). Esos sí son comparables con la memoria.
- **Para medir en `dev`.** En una máquina con GPU, acceso a Hugging Face y claves en variables de entorno:

  ```bash
  csia reproduce run --all --scale dev --dry-run   # comprobar el coste estimado
  csia reproduce run --all --scale dev --yes
  csia reproduce report --preface reports/preface.md
  ```
