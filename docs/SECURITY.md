# Seguridad del investigador automático (`csia.researcher`)

El ejecutor automático de ideas (§4.2.2 de la memoria, Fig. 4.1) ejecuta **código escrito por un LLM**: el LLM ejecutor convierte cada idea en un diff, el diff se aplica al código base y el resultado se lanza (`run.sh` y todo lo que arranque) y se evalúa. Este documento recoge el modelo de amenazas, las defensas y lo que **no** está garantizado.

La memoria apenas trata el aislamiento. Solo dice tres cosas:
- el entorno de ejecución no permite instalar paquetes (L6012–6014; DECISIONS D-RES-11);
- el código de validación de GRPO vive en un fichero aparte "que el ejecutor automático no puede leer ni modificar" (L2985–2987);
- en nanoGPT se congelan los hiperparámetros de evaluación y la validación final usa una inferencia que predice token a token (L2971–2978).

Todo lo demás es diseño propio.

Código: `src/csia/researcher/sandbox/` (*sandboxes*), `src/csia/researcher/executor/diffs.py` (validación de diffs) y `src/csia/researcher/executor/worker.py` (protocolo de ejecución y evaluación protegida).

---

## 1. Modelo de amenazas

**Qué se ejecuta.**
- El código del candidato: el `run.sh` parcheado y todo lo que lance.
- El evaluador protegido (`eval.sh` y lo que llame). En nanoGPT, el evaluador importa la clase del modelo del candidato, así que también ejecuta código del candidato (D-RES-8).

**El adversario.** No hace falta suponer malicia: basta con un LLM que se equivoca o que "optimiza la métrica". Comportamientos que hay que esperar:
- código con fallos;
- bucles infinitos, *fork bombs*, consumo de toda la memoria o del disco;
- procesos que siguen vivos en segundo plano;
- intentos de instalar paquetes o descargar datos o modelos;
- *reward hacking*:
  - modificar el evaluador o su configuración;
  - leer o memorizar los datos de validación;
  - fugas de tokens futuros cambiando la atención;
  - escribir directamente el fichero de resultado;
- leer secretos: variables de entorno (la propia clave del LLM ejecutor), `~/.ssh`, `~/.aws`, el *token* de Hugging Face;
- ideas con inyección de instrucciones que acaban en código destructivo.

**Qué se protege.**
1. Las credenciales y los ficheros del anfitrión.
2. La red, contra exfiltración y descargas.
3. La integridad de la métrica: evaluador, datos de validación y resultado.
4. Los recursos compartidos (GPU, disco, tiempo).
5. Las demás ejecuciones y el almacenamiento común (`pending/`, `runs/`, `results/` y la cola SQLite).

---

## 2. Capas de defensa

### 2.1 Validación del diff (antes de `patch`)
`validate_diff` (`executor/diffs.py`) rechaza los diffs que:
- usan rutas absolutas (`/x`, `C:`, `~`), `..`, componentes vacíos o `.`, barras invertidas o caracteres fuera de `[A-Za-z0-9_.+-/]`;
- crean enlaces simbólicos (modo `120000`) o cambian modos raros;
- contienen parches binarios (`GIT binary patch`, `Binary files … differ`);
- renombran o copian ficheros;
- tocan cualquier fichero fuera de los globs `editable` del entorno;
- tocan cualquier ruta bajo `protected/`, que coincida con un fichero protegido o con un patrón de `protected`, o que **se llame como** un fichero protegido (`eval.sh`, `evaluate.py`, `val.npz`), sin distinguir mayúsculas;
- modifican o borran ficheros binarios editables (p. ej. `data/*.npz`);
- modifican ficheros inexistentes o crean ficheros que ya existen;
- pasan por un enlace simbólico del árbol base;
- superan el tamaño o el número de ficheros máximos.

A `patch` nunca le llega el texto del LLM. Le llega nuestra **re-serialización canónica** del diff analizado, con `--unified` forzado, de modo que es imposible colar *scripts* de `ed` u otros formatos (CVE-2018-1000156, CVE-2019-13638). Se lanza con `-p0 --batch --forward --no-backup-if-mismatch --reject-file=-`; primero va siempre `--dry-run` y siempre sobre una copia. Tras aplicarlo de verdad, se comprueba que los ficheros que cambiaron son exactamente los que nombra el diff.

Los rechazos vuelven al LLM como "log del parche", con un máximo de 2 revisiones (L3006–3008). Los errores de ejecución **nunca** vuelven (D-RES-11).

### 2.2 Empaquetado
- El código parcheado se comprime en un zip determinista: entradas ordenadas, fecha fija y modo 644, sin enlaces.
- El *scheduler* y el *worker* verifican su sha256.
- Al descomprimir se rechazan rutas absolutas, `..`, `:`, enlaces y *zip bombs*: límites de entradas y de bytes descomprimidos, contados al escribir.

### 2.3 Ejecución en *sandbox*
Detalle en la §3. El `run.sh` del candidato se ejecuta en `<work>/code`, con `OUTPUT_DIR=<work>/output` y `PYTHON=<intérprete del sandbox>`, bajo `time_limit_s` y los límites de `resources.yaml`.

### 2.4 Evaluación protegida
- `protected/` (evaluador, `eval.sh`, datos de validación) **nunca** se muestra en el prompt (`render_codebase` solo ve `editable/`).
- Por defecto `protected/` **no** está disponible durante `run.sh`. Su copia de solo lectura, en `<work>/protected` y fuera del árbol del código, se crea cuando el candidato ya ha terminado y sus procesos están muertos. Los entornos que validan durante el entrenamiento (GRPO: "máxima exactitud en validación durante el entrenamiento", L2985) activan `worker.mount_protected_during_run`, y entonces la copia se monta en solo lectura también durante la ejecución.
- **Verificación de hashes, fichero a fichero** (`verify_tree`), justo antes de evaluar y otra vez después. Cuentan todos los ficheros, también `__pycache__/` y los enlaces. Un fichero modificado, añadido o ausente da `protected_tampered`: la evaluación se rechaza y `value = None`. Además, antes de ejecutar, `env.protected_hashes()` debe coincidir con el *digest* registrado cuando se implementó la idea.
- El evaluador corre desde un directorio vacío y recibe `CODE_DIR` y `OUTPUT_DIR` en solo lectura (sin `PYTHONPATH` del candidato). Escribe `RESULT_PATH` en un directorio al que el candidato nunca tuvo acceso.
- El resultado se analiza de forma estricta: objeto JSON y métrica numérica finita. Hay una comprobación opcional de plausibilidad (`worker.metric_range`, que se registra como `outlier`). `value = metric.to_value(metric)`.
- **La métrica se calcula fuera del código del candidato siempre que es posible.** En `toy`, el evaluador reconstruye la red a partir de `model.npz` sin ejecutar nada del candidato.

### 2.5 Política
`Executor` y `Worker` **se niegan** a ejecutar con el *sandbox* de subproceso código de un *backend* LLM que no sea `mock`. Para saltárselo hay que poner `sandbox.allow_weak_isolation: true` de forma explícita (la ejecución se registra como `refused` en caso contrario). Así se aplica la regla del proyecto: "el código generado por LLM nunca se ejecuta fuera de un *sandbox*".

---

## 3. *Sandboxes*

| Mecanismo | `DockerSandbox` | `ApptainerSandbox` (Slurm) | `SubprocessSandbox` (POSIX) | `SubprocessSandbox` (Windows) |
|---|---|---|---|---|
| Red | `--network none`; *allowlist* solo con `limits.network` y una red preparada (`sandbox.network_name`) | `--net --network none` | espacio de nombres de red sin privilegios (`unshare --user --map-current-user --net [--pid]`) si el núcleo lo permite, más guardia de *sockets* de Python y *proxies* inalcanzables | solo guardia de *sockets* de Python y *proxies* inalcanzables |
| Usuario | `--user 65534:65534`, `--cap-drop ALL`, `--security-opt no-new-privileges` | el del trabajo, `--no-privs` | el actual | el actual |
| Sistema de ficheros raíz | `--read-only`, más `--tmpfs /tmp` | imagen SIF inmutable, `--containall` | sin aislamiento | sin aislamiento |
| Montajes | código y salida `rw`, protegido `ro` (en la evaluación también código y salida `ro`) | igual, con `--bind` | permisos de solo lectura en copias fuera del árbol | atributo de solo lectura en copias fuera del árbol |
| *Home* y credenciales | nada montado; entorno construido desde cero (`HOME=/tmp`) | `--no-home --cleanenv --containall` | entorno vacío, `HOME`/`TMP` en un directorio temporal nuevo; **los ficheros del *home* real siguen accesibles** | igual |
| CPU / memoria / procesos | `--cpus`, `--memory` (= `--memory-swap`), `--pids-limit`, `--ulimit cpu` | cgroups de Slurm (opcional: `--memory/--cpus/--pids-limit`) | `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_NPROC` (relativo) y `RLIMIT_CORE=0` | Job Object: memoria del trabajo, CPU de usuario y procesos activos |
| Disco | `--ulimit fsize` y tamaño del *tmpfs* | cuotas del clúster | `RLIMIT_FSIZE` por fichero | **ninguno** |
| Tiempo de reloj | `docker kill` desde el anfitrión | `killpg`; el espacio PID muere con su *init* | `killpg` de la sesión más barrido `psutil` | `TerminateJobObject` más barrido `psutil` |
| Procesos restantes | el contenedor se elimina (`--rm`, `docker rm -f`) | espacio PID | `killpg` al terminar (y espacio PID si existe) | `TerminateJobObject` al terminar; *kill-on-close* |
| GPU | `--gpus` | `--nv` | visibles | visibles |

Cada `ExecResult` registra en `isolation` los mecanismos que estuvieron activos (p. ej. `netns`, `job-object`, `rlimits`). El registro del resultado lo conserva, así que siempre se puede auditar con qué aislamiento corrió cada idea.

---

## 4. Lo que el *sandbox* de subproceso **no** garantiza

`SubprocessSandbox` es para `smoke` y para los tests con `MockLLM`, cuyos diffs están escritos a mano. **No es aislamiento fuerte.**

### En ambos sistemas
- **Sin aislamiento de ficheros.** El candidato corre con el usuario actual y puede leer y escribir todo lo que ese usuario puede:
  - `~/.ssh`, `~/.aws`, `~/.cache/huggingface/token`;
  - el repositorio y el `.venv`: un `.pth` en `site-packages` ejecutaría código en **procesos del anfitrión**;
  - los originales de `protected/` del entorno (se detecta con el hash en la siguiente ejecución, pero no se impide);
  - otras ejecuciones, el almacenamiento y la cola.

  Vaciar el entorno quita **variables**, no **ficheros**.
- **Red solo a nivel de Python.** La guardia de `sitecustomize.py` se puede saltar:
  - con `import _socket`, `ctypes`, `python -I` o `-S`;
  - con programas que no son Python: `curl`, `bash` con `/dev/tcp`, el `ssh.exe` de Git para Windows, que está en el `PATH`.

  Las variables de *proxy* solo frenan a los clientes que las respetan.
- **El solo lectura se puede deshacer** (`chmod`, `attrib -r`; el propietario es el mismo). El hash lo detecta, pero no lo impide.
- No hay filtrado de llamadas al sistema ni aislamiento de GPU, y el candidato compite por la CPU con el anfitrión.

### POSIX
- El espacio de nombres de red depende del núcleo. Ubuntu 24.04 restringe por AppArmor los espacios de usuario sin privilegios; si no está disponible, se cae sin aviso a la guardia de Python (queda reflejado en `isolation`).
- Con el espacio de red, el *loopback* está caído: los programas que usan TCP local, como el *rendezvous* de `torchrun`, fallan. Docker sí tiene el *loopback* activo.
- `RLIMIT_NPROC` cuenta todos los procesos del usuario real; el tope es relativo a los que existen al arrancar.
- `RLIMIT_AS` limita la memoria virtual, no la residente: algunas bibliotecas reservan mucha.
- Un proceso que hace `setsid` y queda huérfano escapa de `killpg`; solo lo atrapan el espacio PID (si existe) o el barrido de `psutil` mientras siga colgando del árbol.
- `preexec_fn` no es seguro en teoría con hilos. El ejecutor en proceso lanza los *workers* desde hilos; en la práctica solo llama a `setrlimit`.

### Windows
- No hay límite de tamaño de fichero ni de disco, ni aislamiento de red más allá de Python.
- El atributo de solo lectura de un directorio no impide crear ficheros dentro: los ficheros nuevos en `protected/` se detectan con el hash, no se impiden.
- El límite de memoria del Job Object cuenta memoria comprometida (*commit*).
- El límite de CPU cuenta solo tiempo de usuario.
- `bash` es el de Git para Windows (MSYS); nunca se usa `C:\Windows\System32\bash.exe`, que es WSL.

---

## 5. Riesgos residuales, también con contenedores

- **El evaluador de nanoGPT importa el código del modelo del candidato** (D-RES-8). Mientras evalúa, ese código se ejecuta con los ficheros protegidos y los datos de validación montados en solo lectura. Mitigaciones:
  1. inferencia token a token y hiperparámetros de evaluación **congelados**, ambos dentro del código protegido (L2971–2978), contra fugas de tokens futuros por cambios en la atención;
  2. montajes `ro` y `RESULT_PATH` en un directorio aparte;
  3. verificación de hashes antes **y después** de evaluar;
  4. detección de valores atípicos: `worker.metric_range`, más la revisión de las pérdidas inverosímilmente bajas frente a la línea base 3,255;
  5. volver a ejecutar la mejor solución en un entorno limpio, como hace la memoria para medir el tiempo hasta 3,28 (L2967–2969, L3354–3355).
- **Validación durante el entrenamiento (GRPO).** Con `mount_protected_during_run`, el candidato puede leer los datos de validación mientras entrena. La memoria impide que el ejecutor *vea* o *modifique* ese código (L2985–2987), pero no que el proceso lea los datos. Mitigaciones: el evaluador protegido es quien calcula la exactitud; se buscan valores atípicos; se revisan a mano los diffs de las mejores ideas.
- **Escapes de contenedor** por vulnerabilidades del núcleo o del *runtime*: hay que mantener Docker y Apptainer al día, y se puede usar gVisor (`sandbox.extra_args: ["--runtime", "runsc"]`).
- **GPU.** La memoria de la GPU y los controladores son compartidos; no se aíslan ejecuciones en la misma GPU.
- **Disco.** `--ulimit fsize` limita cada fichero, no el total que se escribe en los montajes `rw`. Hay que usar cuotas o volúmenes con tamaño.
- **Los logs son datos no confiables.** Se guardan en `runs/` y `results/` y el ideador puede verlos. Nunca se interpretan como instrucciones, y conviene tratarlos como posible inyección si se muestran a un LLM.
- **Cadena de suministro.** Las imágenes se fijan por *digest* (`image@sha256:…`; `DockerSandbox` avisa si no lo están) y `pull: never` impide descargas implícitas.

---

## 6. Reglas operativas

1. Código de LLM reales solo en `docker` o `apptainer`. `SubprocessSandbox` queda para `MockLLM` (tests y `smoke`), y el `Executor` lo impone.
2. Nunca se montan credenciales, `~`, `~/.ssh`, `~/.aws`, el *socket* de Docker ni el repositorio completo. Solo se montan `<work>/code`, `<work>/output`, `<work>/protected` y, en la evaluación, `<work>/result`. Si el entorno declara datos preparados (`EnvSpec.data`, D-RES-22):
   - `$CSIA_ENV_DATA/<env>/public` se monta en solo lectura en la ejecución y en la evaluación (`DATA_DIR`);
   - `$CSIA_ENV_DATA/<env>/heldout` (los datos de validación), **solo** en la evaluación (`HELDOUT_DIR`).

   En el *sandbox* de subproceso esos directorios son los originales del usuario y no se les cambian los permisos, así que el candidato podría escribir en ellos. Es una razón más para no usarlo con código de LLM reales.
3. Sin red. Si un entorno la necesitara de verdad, se usa una red Docker preparada con *allowlist* explícita (`sandbox.network_name`), nunca el *bridge* por defecto. Apptainer no ofrece *allowlist*.
4. Las imágenes van fijadas por *digest* y preconstruidas con todas las dependencias, porque en tiempo de ejecución no se instala nada (D-RES-11). Se usa `pull: never` y se descargan a mano (`docker pull imagen@sha256:…`).
5. Los *workers* corren con un usuario de servicio sin privilegios, en máquinas dedicadas: nunca en la estación de trabajo que tiene las claves.
6. Las claves del LLM ejecutor solo existen, como variables de entorno, en el proceso *implementer*. Los *workers* no las necesitan y nunca las reciben.
7. `worker.keep_work: false` en producción, para que los directorios de trabajo se borren.
8. Antes de publicar un resultado, se revisan a mano los diffs de las mejores soluciones.

---

## 7. Verificación

Tests (`tests/unit/researcher/`), todos sin red y sin LLM reales:
- `test_diffs.py`. Rechazo de diffs que tocan:
  - `eval.sh`, `evaluate.py` o `data/val.npz`;
  - `protected/`;
  - rutas absolutas o con `..`;
  - enlaces simbólicos o parches binarios;
  - renombrados;
  - ficheros no editables o binarios editables.

  También: aplicación con `--dry-run` y real, `--forward`, ausencia de `.rej`/`.orig`.
- `test_sandbox.py`:
  - el entorno no expone `ANTHROPIC_API_KEY` ni otras claves del padre;
  - las conexiones y búsquedas DNS remotas fallan, el *loopback* funciona;
  - el límite de reloj mata el árbol de procesos completo, nietos incluidos;
  - los procesos en segundo plano mueren con la orden;
  - el límite de memoria se aplica;
  - el montaje de solo lectura funciona;
  - las órdenes Docker y Apptainer se generan bien.

  La prueba con Docker real es `posix_only` y se salta si no hay `docker` o la imagen no está descargada.
- `test_executor.py`:
  - un candidato que intenta conectarse a la red se registra como fallo;
  - la manipulación del evaluador protegido se detecta y la evaluación se rechaza;
  - un *timeout* da `run_timeout`;
  - la política rechaza el *sandbox* débil con un *backend* real.
