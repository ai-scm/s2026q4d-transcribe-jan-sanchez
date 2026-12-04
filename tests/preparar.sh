#!/bin/sh
# Ejecutar en el contenedor con /audios y, opcionalmente, /videos en solo lectura.
set -eu

capitulo_1=/audios/Lazarillo_de_Tormes_1_anonimo_64kb.mp3
capitulo_5=/audios/Lazarillo_de_Tormes_5_anonimo_64kb.mp3
video=${1:-}

ffmpeg -hide_banner -loglevel error -nostdin -n \
    -ss 45 -i "$capitulo_1" \
    -t 25 -map 0:a:0 -c:a libmp3lame -q:a 4 /media/corto.mp3

if [ -n "$video" ]; then
    ffmpeg -hide_banner -loglevel error -nostdin -n \
        -i "$video" \
        -t 300 -map 0:v:0 -map 0:a:0 -vf scale=-2:360 \
        -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac /media/medio.mp4
else
    # Un MP4 real con imagen fija permite probar video sin descargar otra fuente.
    ffmpeg -hide_banner -loglevel error -nostdin -n \
        -f lavfi -i 'color=c=black:s=320x180:r=1' -i "$capitulo_5" \
        -t 300 -map 0:v:0 -map 1:a:0 \
        -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac /media/medio.mp4
fi

# La copia del capítulo completo conserva el audio original.
cp "$capitulo_5" /media/

# Control de más de dos horas: voz al principio y al final para comprobar el reloj.
ffmpeg -hide_banner -loglevel error -nostdin -n \
    -i /media/corto.mp3 \
    -filter_complex '[0:a]atrim=duration=25,asplit=2[inicio][final];[inicio]apad=pad_dur=7450[base];[base][final]concat=n=2:v=0:a=1[audio]' \
    -map '[audio]' -ar 16000 -ac 1 -c:a libmp3lame -b:a 24k /media/extenso.mp3
