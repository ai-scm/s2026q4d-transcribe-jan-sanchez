# s2026q4d-transcribe-jan-sanchez

Servicio local de transcripción: convierte un `.mp3` o `.mp4` en un `.sub` con texto y timestamps, en la misma carpeta del archivo original. Usa **Whisper Small multilingüe**, funciona en CPU por defecto y puede ejecutarse en un contenedor **sin conexión de red**.

[Instalación y uso](#construcción-y-uso) · [Configuración](#configuración) · [Arquitectura](#arquitectura-e-implementación) · [Pruebas y métricas](#pruebas-y-resultados)

## Qué problema resuelve

Queremos subtitular reuniones, videos o grabaciones largas sin subirlos a un proveedor. Hay dos partes: reconocer lo que se dice y mantener sincronizado el texto con el medio. Un archivo comprimido puede ocupar poco en disco y expandirse a cientos de MiB cuando se decodifica. Por eso la herramienta procesa el audio por bloques y escribe el subtítulo conforme recibe los resultados.

## Estructura del proyecto

| Archivo o carpeta | Qué contiene |
| --- | --- |
| [`src/transcribir.py`](src/transcribir.py) | Código fuente de la CLI. El contenedor lo instala como `transcribir`. |
| [`Dockerfile`](Dockerfile) | Imagen de CPU y variantes opcionales para Radeon (Vulkan) y NVIDIA (CUDA). |
| [`transcribir-local`](transcribir-local) | Ejecuta la imagen Vulkan en Linux y expone los dispositivos Radeon detectados. |
| [`requirements.txt`](requirements.txt) | Versiones de las principales dependencias de Python. |
| [`tests/`](tests/) | Preparación de muestras, validación con la CLI real y pruebas unitarias. |
| [`resultados/`](resultados/) | Subtítulos de ejemplo de las pruebas con medios de distintas duraciones. |

`media/` es el directorio local del ejemplo. `mp_3/` y `mp_4/` contienen las muestras originales. Las tres carpetas están excluidas por `.gitignore`, y `.dockerignore` evita enviar los medios al construir la imagen.

## Construcción y uso

En el host solo se necesita Docker. Ejecuta desde la raíz del repositorio en una terminal Linux:

```bash
docker build -t transcribe-local .
mkdir -p media
# Coloca pelicula.mp4 o un MP3 en ./media.
docker run -d --name transcripcion --network none \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/media,target=/media" \
  transcribe-local

docker exec transcripcion transcribir /media/pelicula.mp4
# Resultado en el host: ./media/pelicula.sub
```

La construcción descarga la imagen base, las dependencias y los pesos de Whisper de una revisión específica. Al ejecutar, el modelo se lee desde la imagen y los medios se leen desde el volumen; `--network none` permite comprobar que no se usa ninguna API de transcripción. `--user` hace que los archivos generados pertenezcan al usuario del host. El `.sub` aparece junto al medio que pasaste al comando, por eso `./media/pelicula.mp4` produce `./media/pelicula.sub`. `resultados/` contiene copias de evidencias de prueba, no es el destino de las transcripciones nuevas.

### Un solo contenedor

Python, FFmpeg, Whisper y el modelo viven en la misma imagen. Python inicia FFmpeg como subproceso y consume su audio por una tubería. Docker Compose es opcional: serviría para guardar la configuración de `docker run` en YAML, pero aquí basta un contenedor.

El contenedor queda activo con `sleep infinity` para reutilizarlo con `docker exec`. Si la terminal interrumpe un `docker exec` sin TTY, la transcripción puede seguir dentro; compruébalo con `docker top transcripcion` antes de lanzar otra. Usa `docker exec -it` para una sesión interactiva, `docker stop transcripcion` para detener el contenedor y `docker start transcripcion` para volver a iniciarlo. Los `.transcribir-*.tmp` son archivos de trabajo que pueden quedar tras una interrupción abrupta; el `.sub` definitivo solo se publica al terminar.

El aviso de ONNX Runtime `Failed to persist telemetry device ID; using an in-memory identifier` indica que no pudo guardar ese identificador en disco con el usuario del contenedor. La transcripción local puede continuar.

### Si ya existe el `.sub`

```bash
# Confirma con «s» o «sí». Enter conserva el archivo existente.
docker exec -it transcripcion transcribir /media/pelicula.mp4

# Automatización: reemplaza el archivo cuando termina la transcripción.
docker exec transcripcion transcribir --force /media/pelicula.mp4
```

Una ejecución sin terminal interactiva y sin `--force` devuelve error si la salida ya existe. Las rutas con espacios se pasan entre comillas.

### Configuración

Una opción de comando tiene precedencia sobre su variable de entorno. Es posible fijar variables al crear el contenedor con `docker run -e ...` o para una sola ejecución con `docker exec -e ...`.

| Opción | Variable de entorno | Valor inicial |
| --- | --- | --- |
| `--language` | `TRANSCRIBE_LANGUAGE` | `es`. Usa, por ejemplo, `en` para un archivo en inglés. El texto queda en el idioma hablado. |
| `--model` | `TRANSCRIBE_MODEL` | `/opt/models/small`. Ruta de un modelo **local** CTranslate2; se puede montar un directorio adicional en solo lectura. |
| `--device` | `TRANSCRIBE_DEVICE` | `auto`: Vulkan si está disponible, CPU en caso contrario. `cpu` fuerza CPU. La imagen NVIDIA usa `cuda`. |
| `--compute-type` | `TRANSCRIBE_COMPUTE_TYPE` | `int8` en CPU y `float16` en CUDA. Una precisión explícita selecciona CTranslate2 en modo `auto`. |
| `--chunk-seconds` | `TRANSCRIBE_CHUNK_SECONDS` | `60`, con rango de 15 a 120. Límite de audio por bloque de inferencia externa. |
| `--cpu-threads` | `TRANSCRIBE_CPU_THREADS` | `4` hilos de inferencia por ejecución. |
| `--beam-size` | `TRANSCRIBE_BEAM_SIZE` | `3` hipótesis durante la búsqueda. `1` suele reducir el tiempo de decodificación. |
| `--no-vad` | — | Silero VAD está habilitado. Desactívalo si el filtro omite voz muy tenue. |

```bash
docker exec transcripcion transcribir --help
docker exec transcripcion transcribir --language en --chunk-seconds 45 \
  --cpu-threads 2 "/media/English interview.mp3"
```

Para reemplazar el modelo, monta su directorio en el contenedor y pasa su ruta a `--model`. Usa un modelo convertido para CTranslate2 con sus archivos de vocabulario, `config.json`, `model.bin` y `tokenizer.json`. Para otros idiomas, elige un modelo multilingüe.

### GPU AMD Radeon con Vulkan (opcional, Linux)

En el Lenovo ThinkPad E16 Gen 1 con Ryzen 5 7530U, la variante `vulkan` usa
Mesa RADV y Whisper Small en formato GGML mediante `whisper.cpp`. El script
detecta los dispositivos Radeon del host y los comparte con Docker. Si
Whisper no puede iniciar Vulkan o falla durante la inferencia, el comando
reinicia la transcripción en CPU con Faster Whisper `int8`. El modo
automático no usa CUDA. La terminal indica el motor elegido.

```bash
docker build --target vulkan -t transcribe-local:vulkan .
./transcribir-local media/cuidemos-el-planeta.mp4
# Para forzar CPU y regenerar el subtítulo:
./transcribir-local media/cuidemos-el-planeta.mp4 --device cpu --force
```

El MP4 debe existir en el host y el `.sub` se guarda junto a él. La imagen
descarga ambos modelos durante la construcción y funciona sin conexión.
Si indicas un directorio de modelo CTranslate2 distinto del predeterminado,
el modo `auto` usa ese modelo en CPU.

### GPU NVIDIA (opcional)

En un host Linux con GPU NVIDIA compatible, driver que soporte CUDA 12.4 y [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):

```bash
docker build --target gpu -t transcribe-local:gpu .
docker run -d --name transcripcion-gpu --network none --gpus all \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/media,target=/media" \
  transcribe-local:gpu
docker exec transcripcion-gpu transcribir /media/entrevista.mp4
```

Esta variante incorpora las bibliotecas CUDA 12 y cuDNN 9. El dispositivo `cuda` de CTranslate2 requiere NVIDIA.

## Formato de salida

El requisito fija la extensión `.sub`. El contenido se escribe en **SubRip**, con texto UTF-8, numeración y tiempos `HH:MM:SS,mmm`. Se puede importar en un reproductor que acepte SubRip; si el programa decide el formato según la extensión, crea una copia con extensión `.srt`.

```text
1
00:00:00,910 --> 00:00:06,910
mayormente que los gustos no son todos unos, más los que uno no come, otro se pierde por ello.
```

Los tiempos se refieren al medio original y pueden superar una hora. El comando devuelve un error si no hay pista de audio, falla la decodificación o no se detecta texto.

## Arquitectura e implementación

```mermaid
flowchart LR
    A["Host: pelicula.mp4"] -->|"Montaje /media"| B["CLI transcribir"]
    B --> C["FFmpeg: primera pista de audio"]
    C -->|"Tubería PCM mono a 16 kHz"| D["Python y NumPy: un bloque"]
    D --> E["Silero VAD + Faster Whisper o whisper.cpp"]
    E -->|"Texto, inicio, fin"| F["Tiempos globales + SubRip"]
    F --> G["Archivo temporal junto al medio"]
    G -->|"Publicación al terminar"| H["Host: pelicula.sub"]
```

### Herramientas y por qué se usan

| Herramienta | Papel en el proyecto |
| --- | --- |
| **Docker** | Empaqueta el entorno y el modelo. El montaje directo comparte una carpeta del host con el contenedor para leer medios y guardar subtítulos sin copiarlos hacia o desde Docker. |
| **Debian, Python y pip** | La imagen `python:3.12-slim-bookworm` aporta Python; `apt` instala FFmpeg y GNU `time`, y `pip` instala las dependencias declaradas. Python valida la entrada, orquesta la decodificación, calcula timestamps y escribe el resultado. |
| **FFmpeg y NumPy** | FFmpeg decodifica la primera pista de audio como PCM mono a 16 kHz y la entrega por una tubería, sin crear un WAV intermedio. NumPy convierte cada bloque de enteros de 16 bits a `float32` en el rango `[-1, 1)` para `faster-whisper`. |
| **Whisper y `faster-whisper`** | Whisper es el modelo de OpenAI que convierte características del audio en tokens de texto y tiempo. `faster-whisper` implementa esa tarea y entrega los segmentos como iterador. Se transcribe en el idioma hablado. |
| **CTranslate2** | Motor de inferencia de `faster-whisper`. Ejecuta los pesos convertidos con operaciones optimizadas y permite usar CPU `int8` o CUDA en GPU NVIDIA. |
| **Silero VAD y ONNX Runtime** | ONNX Runtime ejecuta el detector de actividad de voz Silero. El filtro evita enviar silencios a Whisper; `faster-whisper` restaura las posiciones originales para que los subtítulos mantengan los tiempos del medio. |
| **Hugging Face Hub** | Distribuye los pesos de `Systran/faster-whisper-small` en una revisión fija durante la construcción. En ejecución se usan archivos locales y `HF_HUB_OFFLINE=1`. |
| **`ffprobe`, GNU `time` y `unittest`** | `ffprobe` mide la duración del medio, GNU `time` registra tiempo y memoria residente, y `unittest` comprueba casos de borde sin ejecutar el modelo sobre medios largos. |

### Cómo se procesa un archivo

1. **Validar y decidir la sobrescritura.** La CLI acepta MP3 y MP4, calcula el destino con `with_suffix(".sub")` y comprueba si ya existe antes de cargar el modelo.
2. **Decodificar una sola vez.** `-map 0:a:0` selecciona la primera pista. FFmpeg conserva sus tiempos relativos al origen del medio y el remuestreo representa, por ejemplo, un retraso inicial del audio con silencio. No se decodifican los fotogramas del video.
3. **Reconocer por bloques.** Una sola instancia de `WhisperModel` procesa todos los bloques de esa ejecución. Python no solicita el siguiente hasta terminar el anterior; cuando se llena el búfer de la tubería, FFmpeg espera.
4. **Calcular tiempos globales.** Se cuentan las muestras previas en vez de sumar tiempos redondeados. Si el bloque comienza en `00:01:00,000` y Whisper devuelve un inicio a los `2,25 s`, el subtítulo empieza en `00:01:02,250`. Se limitan los fines al bloque y se ajustan o descartan intervalos solapados o inválidos.
5. **Publicar el resultado completo.** Python escribe en un temporal en la misma carpeta. Si todo termina bien, usa un enlace duro para publicar sin pisar un archivo creado por otra ejecución; con sobrescritura autorizada usa `os.replace`. Así, un error de decodificación o inferencia no sustituye un subtítulo anterior por uno parcial. El montaje debe permitir escritura y admitir enlaces duros, como en ext4.

### Elección del modelo y control de memoria

**Whisper Small multilingüe** tiene 244 millones de parámetros y admite español. Se eligió como punto intermedio entre `tiny`/`base`, más ligeros, y `medium`/`large`, que requieren más cálculo y memoria. CPU `int8`, cuatro hilos y una búsqueda de tres hipótesis equilibran el uso de recursos. `int8` reduce la memoria de los pesos; la calidad y la velocidad dependen del medio y el hardware. En las muestras se obtuvo texto reconocible en español, aunque también errores como «hidrofera» por «hidrosfera». No se calculó la tasa de error por palabra ni se compararon modelos sobre una referencia común.

**El audio no se lee completo.** Dos horas de audio mono a 16 kHz ocuparían unos 439 MiB como `float32`. En cambio, un bloque de 60 segundos contiene unos **1,83 MiB** de PCM y **3,66 MiB** de muestras `float32`. El proceso también usa memoria para el modelo, las características y los búferes, pero no acumula los bloques ni los subtítulos en RAM a medida que el archivo crece. La duración aumenta el trabajo y el espacio en disco, no el tamaño del bloque. Varias ejecuciones a la vez sí cargan varias instancias del modelo.

Los bloques no se solapan ni comparten texto previo, lo que reduce duplicados entre bloques, aunque una palabra o frase cortada puede perder contexto. Un bloque mayor reduce esos cortes a costa de más memoria intermedia. La primera versión procesa una pista por comando y no identifica hablantes ni reanuda transcripciones parciales.

Referencias: [Whisper](https://github.com/openai/whisper#available-models-and-languages), [Faster Whisper](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1), [CTranslate2](https://opennmt.net/CTranslate2/) y [FFmpeg](https://ffmpeg.org/ffmpeg.html).

## Pruebas y resultados

El 4 de diciembre de 2026 se ejecutaron las cuatro pruebas de integración con `--network none` en un AMD Ryzen 5 7530U (Linux x86-64, Docker 29.10.1, Python 3.12.16 y FFmpeg 5.1.9), con la configuración predeterminada de CPU. En los cuatro casos se obtuvo texto, los tiempos quedaron ordenados y una segunda ejecución sin `--force` conservó el `.sub`. También pasaron las cuatro pruebas unitarias. La variante GPU se construyó; no se midió inferencia en GPU porque el equipo no tenía una NVIDIA.

| Muestra | Duración | Tiempo de pared | RTF | Pico RSS | Subtítulos | Último fin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [MP3 corto](resultados/corto.sub): 25 segundos del capítulo 1 de *Lazarillo de Tormes*, a partir del segundo 45 | 25,08 s | 5,71 s | 0,228 | 685,1 MiB | 4 | `00:00:23,910` |
| [MP4](resultados/medio.sub): imagen fija con los primeros cinco minutos del capítulo 5 | 5 min | 66,55 s | 0,222 | 805,9 MiB | 60 | `00:04:59,960` |
| [MP3 completo](resultados/Lazarillo_de_Tormes_5_anonimo_64kb.sub): capítulo 5 de *Lazarillo de Tormes* (LibriVox), sin recortar ni recodificar | 7 min 23,82 s | 106,75 s | 0,241 | 846,0 MiB | 85 | `00:07:18,660` |
| [MP3 extenso](resultados/extenso.sub): dos copias del recorte con silencio en medio | 2 h 05 min | 24,90 s | 0,003 | 806,5 MiB | 4 | `02:04:59,500` |

El **tiempo de pared** incluye la carga del modelo, sin contar la preparación del medio ni la segunda ejecución. El **RTF** divide ese tiempo entre la duración del archivo; `0,241` equivale a unos 14 segundos de trabajo por minuto de audio. El **pico RSS** mide la memoria residente reportada por GNU `time` para el comando; el total del contenedor y la VRAM se miden por separado.

El archivo de 2 h 05 min dura unas 299 veces más que el recorte, y su pico RSS fue un 18 % mayor. La voz reapareció después de dos horas y conservó su posición en el `.sub`. Como casi todo el archivo es silencio, ese tiempo de procesamiento no estima cuánto tardarían dos horas de conversación.

### Cómo reproducir las pruebas

Desde la raíz del repositorio, construye la imagen `transcribe-local` como se indica arriba. Descarga los capítulos [1](https://archive.org/download/lazarillo_0912_librivox/Lazarillo_de_Tormes_1_anonimo_64kb.mp3) y [5](https://archive.org/download/lazarillo_0912_librivox/Lazarillo_de_Tormes_5_anonimo_64kb.mp3) de [LibriVox](https://librivox.org/lazarillo-de-tormes/) y guárdalos con sus nombres originales en `mp_3/lazarillo_0912_librivox/`. El script genera un MP4 de cinco minutos con imagen fija y voz del capítulo 5, además de las muestras MP3. La preparación y la transcripción se ejecutan en Docker sin red:

```bash
pruebas=$(mktemp -d)
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/mp_3/lazarillo_0912_librivox,target=/audios,readonly" \
  --mount "type=bind,source=$PWD/tests,target=/tests,readonly" \
  --mount "type=bind,source=$pruebas,target=/media" \
  transcribe-local sh /tests/preparar.sh

docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/tests,target=/tests,readonly" \
  --mount "type=bind,source=$pruebas,target=/media" \
  transcribe-local python /tests/validar.py \
  /media/corto.mp3 /media/medio.mp4 \
  /media/Lazarillo_de_Tormes_5_anonimo_64kb.mp3 /media/extenso.mp3

ls -lh "$pruebas"
```

Para usar un video como fuente del MP4, monta su carpeta en `/videos` en el primer `docker run` y añade su ruta: `transcribe-local sh /tests/preparar.sh "/videos/entrada.webm"`.

[`tests/validar.py`](tests/validar.py) mide la CLI real y verifica la salida junto a la entrada, el texto no vacío, la numeración consecutiva, el formato de los tiempos y el orden sin solapes. También comprueba que los tiempos no sobrepasen la duración de `ffprobe` (margen de 250 ms) y que una segunda ejecución conserve el `.sub`. Puedes usar tus propios medios montando un directorio con copias que aún no tengan `.sub` y pasando sus rutas al validador.

Las pruebas unitarias comprueban desplazamiento y recorte de tiempos, confirmación, conservación de un `.sub` ante un fallo y protección ante escrituras concurrentes:

```bash
docker run --rm --network none \
  --mount "type=bind,source=$PWD,target=/proyecto,readonly" \
  -e PYTHONPATH=/proyecto/src \
  -e PYTHONDONTWRITEBYTECODE=1 \
  transcribe-local python -m unittest discover -v -s /proyecto/tests
```

También se verificaron cinco minutos de *Cuidemos el planeta Tierra* convertidos desde WebM (46 subtítulos), un MP4 con la pista desplazada tres segundos, rutas con espacios y tildes, el rechazo de un WebM y el manejo de un MP3 silencioso y un MP4 sin audio. En terminal se probó rechazar y aceptar la sobrescritura, además de usar `--force`.
