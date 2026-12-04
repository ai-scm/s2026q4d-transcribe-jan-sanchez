# s2026q4d-transcribe-jan-sanchez

Servicio local de transcripción: convierte un `.mp3` o `.mp4` en un `.sub` con texto y timestamps, en la misma carpeta del archivo original. Usa **Whisper Small multilingüe**, funciona en CPU por defecto y puede ejecutarse en un contenedor **sin conexión de red**.

[Instalación y uso](#construcción-y-uso) · [Configuración](#configuración) · [Arquitectura](#arquitectura-e-implementación) · [Pruebas y métricas](#pruebas-y-resultados)

## Qué problema resuelve

Queremos subtitular reuniones, videos o grabaciones largas sin subirlos a un proveedor. Hay dos partes: reconocer lo que se dice y mantener sincronizado el texto con el medio. Un archivo comprimido puede ocupar poco en disco y expandirse a cientos de MiB cuando se decodifica. Por eso la herramienta procesa el audio por bloques y escribe el subtítulo conforme recibe los resultados.

## Estructura del proyecto

| Archivo o carpeta | Qué contiene |
| --- | --- |
| [`src/transcribir.py`](src/transcribir.py) | Punto de entrada compatible `transcribir`. |
| [`src/transcriber/`](src/transcriber/) | Paquete con CLI, configuración, orquestación, FFmpeg, hardware, serialización y backends. |
| [`Dockerfile`](Dockerfile) | Imágenes de CPU, AMD (Vulkan/RADV) y NVIDIA (CUDA). |
| [`compose.yaml`](compose.yaml) | Perfiles Compose para CPU, Radeon/Vulkan y NVIDIA/CUDA. |
| [`requirements.txt`](requirements.txt) | Versiones de las principales dependencias de Python. |
| [`tests/`](tests/) | Validador de salida para medios reales y pruebas unitarias. |

`media/` es el directorio local de entrada/salida. Coloca ahí tus medios antes
de usar Compose; `.dockerignore` evita incluirlos al construir la imagen.

## Construcción y uso

En el host solo se necesita Docker y Docker Compose. Desde la raíz del
repositorio, configura una vez los IDs de usuario/grupo para que los archivos
generados sean tuyos. El `.env` queda ignorado por Git:

```bash
render_gid="$(getent group render | cut -d: -f3 || true)"
printf 'LOCAL_UID=%s\nLOCAL_GID=%s\nRENDER_GID=%s\n' \
  "$(id -u)" "$(id -g)" "$render_gid" > .env
```

Coloca un audio en `media/`, levanta el servicio CPU y transcríbelo:

```bash
mkdir -p media
cp "/ruta/a/tu/audio.mp3" media/entrevista.mp3
docker compose up -d transcriber
docker compose exec transcriber transcribir /media/entrevista.mp3
# Resultado: media/entrevista.sub
ls -l media/entrevista.sub
head -n 8 media/entrevista.sub
```

Para un video, copia `pelicula.mp4` a `media/` y ejecuta
`docker compose exec transcriber transcribir /media/pelicula.mp4`; el resultado
será `media/pelicula.sub`. La ruta pasada al comando es la ruta dentro del
contenedor (`/media/...`), y el volumen permite ver el resultado en el host.
La primera ejecución construye la imagen y descarga el modelo; las
transcripciones usan los pesos locales y no llaman a servicios externos.

Detén el servicio cuando termines con `docker compose down`.

### Docker Compose con GPU

En Radeon Linux, Compose toma el GID render guardado en `.env`:

```bash
docker compose --profile vulkan up -d transcriber-vulkan
docker compose exec transcriber-vulkan transcribir /media/entrevista.mp3
```

Para NVIDIA, con NVIDIA Container Toolkit:

```bash
docker compose --profile nvidia up -d transcriber-gpu
docker compose exec transcriber-gpu transcribir /media/entrevista.mp3
```

En Vulkan, `auto` intenta primero whisper.cpp sobre Vulkan y reinicia el trabajo
desde el principio con Faster Whisper en CPU si la inicialización o inferencia
GPU falla. Se puede forzar CPU con `--device cpu`; `--device vulkan` hace que
un error de GPU se reporte en vez de usar fallback. Los tres servicios montan
`./media` en `/media`, y el `.sub` aparece junto al medio.

### Un solo contenedor

Python, FFmpeg, Whisper y el modelo viven en la misma imagen. Python inicia
FFmpeg como subproceso y procesa un bloque de audio por vez. Compose ofrece el
servicio CPU `transcriber` y los perfiles opcionales `vulkan` y `nvidia`.

El contenedor queda activo con `sleep infinity` para reutilizarlo con
`docker compose exec`. Puedes consultar el servicio con `docker compose ps` y
sus mensajes con `docker compose logs transcriber`. Los archivos temporales de
trabajo pueden quedar tras una interrupción abrupta; el `.sub` definitivo solo
se publica al completar la transcripción.

El aviso de ONNX Runtime `Failed to persist telemetry device ID; using an in-memory identifier` indica que no pudo guardar ese identificador en disco con el usuario del contenedor. La transcripción local puede continuar.

### Si ya existe el `.sub`

```bash
# Confirma con «s» o «sí». Enter conserva el archivo existente.
docker compose exec -it transcriber transcribir /media/entrevista.mp3

# Automatización: reemplaza el archivo cuando termina la transcripción.
docker compose exec transcriber transcribir --force /media/entrevista.mp3
```

Una ejecución sin terminal interactiva y sin `--force` devuelve error si la salida ya existe. Las rutas con espacios se pasan entre comillas.

### Errores habituales

- **`Permission denied` en `/media/*.tmp`:** comprueba que `.env` contenga el
  UID/GID del usuario propietario de `media/` y recrea el servicio. Estos
  valores se aplican al crear el contenedor.
- **`metadata_errors` al decodificar:** reconstruye la imagen para instalar la
  versión de PyAV fijada como compatible con Faster Whisper 1.2.1:
  `docker compose build transcriber`.

### Configuración

Una opción de comando tiene precedencia sobre su variable de entorno. Puedes
configurar variables al crear el contenedor con Compose o para una ejecución
con `docker compose exec -e NOMBRE=valor transcriber ...`.

| Opción | Variable de entorno | Valor inicial |
| --- | --- | --- |
| `--language` | `TRANSCRIBE_LANGUAGE` | `es`. Usa, por ejemplo, `en` para un archivo en inglés. El texto queda en el idioma hablado. |
| `--model` | `TRANSCRIBE_MODEL` | `/opt/models/small`. Ruta de un modelo **local** CTranslate2; se puede montar un directorio adicional en solo lectura. |
| `--device` | `TRANSCRIBE_DEVICE` | `cpu` por defecto; `auto` intenta Vulkan y cae a CPU; `cuda` activa NVIDIA GPU; `vulkan` fuerza Radeon/Vulkan. |
| `--compute-type` | `TRANSCRIBE_COMPUTE_TYPE` | `int8` en CPU y `float16` en CUDA por defecto; se puede especificar explícitamente. |
| `--chunk-seconds` | `TRANSCRIBE_CHUNK_SECONDS` | `600`. Duración principal del bloque; el solapamiento se suma al audio decodificado. Vulkan admite este parámetro hasta 600 s. |
| `--cpu-threads` | `TRANSCRIBE_CPU_THREADS` | `4` hilos de inferencia por ejecución. |
| `--beam-size` | `TRANSCRIBE_BEAM_SIZE` | `5` hipótesis durante la búsqueda. Valores menores pueden acelerar la inferencia. |

```bash
docker compose exec transcriber transcribir --help
docker compose exec transcriber transcribir --language en --chunk-seconds 45 \
  --cpu-threads 2 "/media/English interview.mp3"
```

Para reemplazar el modelo, monta su directorio en el contenedor y pasa su ruta a `--model`. Usa un modelo convertido para CTranslate2 con sus archivos de vocabulario, `config.json`, `model.bin` y `tokenizer.json`. Para otros idiomas, elige un modelo multilingüe.

### Uso de GPU NVIDIA (opcional)

La aceleración NVIDIA usa CTranslate2/CUDA y requiere NVIDIA Container Toolkit.
La forma recomendada, usando Compose, es:

```bash
LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)" \
  docker compose --profile nvidia up -d transcriber-gpu
docker compose exec transcriber-gpu transcribir /media/entrevista.mp3
```

Esta variante incorpora las bibliotecas CUDA 12 y cuDNN 9. El servicio ya
configura `cuda`; en CPU no se necesita GPU.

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
4. **Calcular tiempos globales.** Cada segmento se desplaza por el inicio del bloque. Se recortan los tiempos al archivo y se descartan o ajustan intervalos solapados e inválidos.
5. **Publicar el resultado completo.** Python escribe en un temporal en la misma carpeta y lo reemplaza al terminar. Un fallo de decodificación o inferencia no publica una salida parcial ni reemplaza el `.sub` anterior.

### Elección del modelo y control de memoria

**Whisper Small multilingüe** tiene 244 millones de parámetros y admite español. Se eligió como punto intermedio entre `tiny`/`base`, más ligeros, y `medium`/`large`, que requieren más cálculo y memoria. CPU `int8`, cuatro hilos y una búsqueda de cinco hipótesis equilibran el uso de recursos. `int8` reduce la memoria de los pesos; la calidad y la velocidad dependen del medio y el hardware.

**El audio no se lee completo.** Se extrae un bloque de hasta 600 segundos más el solapamiento (un segundo por defecto) a WAV temporal antes de cada inferencia. Diez minutos de PCM mono de 16 kHz ocupan unos 18,3 MiB, más el segundo de solapamiento, búferes y características del modelo. La herramienta no acumula todos los bloques ni subtítulos en RAM: aumenta el tiempo de trabajo, no el tamaño de bloque, cuando crece la duración. Varias ejecuciones en paralelo sí cargan varias instancias del modelo.

Los bloques tienen un solapamiento configurable de un segundo por defecto; se descartan los segmentos duplicados en esa zona. Aun así, una palabra cortada puede perder contexto. Un bloque mayor reduce esos cortes a costa de más memoria intermedia. La herramienta procesa una pista por comando, no identifica hablantes ni reanuda transcripciones parciales.

Referencias: [Whisper](https://github.com/openai/whisper#available-models-and-languages), [Faster Whisper](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1), [CTranslate2](https://opennmt.net/CTranslate2/) y [FFmpeg](https://ffmpeg.org/ffmpeg.html).

## Pruebas y resultados

Las pruebas unitarias disponibles se ejecutan desde la raíz del proyecto:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Para probar medios reales de distinta duración, coloca un archivo corto, uno de
varios minutos y uno largo en `media/`, asegurándote de que todavía no tengan
un `.sub`. El validador comprueba que la salida no esté vacía, que los tiempos
sean válidos y ordenados, que no excedan la duración del medio y que una
segunda ejecución proteja el `.sub` existente:

```bash
docker compose up -d transcriber
docker compose exec transcriber python /tests/validar.py \
  /media/audio-corto.mp3 /media/video-varios-minutos.mp4 /media/audio-largo.mp3
```

El validador registra duración, tiempo de ejecución y pico RSS para cada medio.
Compara RSS entre las duraciones para comprobar que la memoria no crece en
proporción al tamaño total del audio. Los archivos de prueba no se incluyen:
usa medios propios y sustituye los nombres del ejemplo por sus nombres reales.
