#!/bin/bash
# Convertit une vidéo en cinématique lisible par le moteur :
#   assets/video/trailer.mjpeg  (images JPEG 1280x720 à 24 i/s, sans son)
#   assets/video/trailer.ogg    (piste audio Vorbis)
# Le trailer sert de fond animé au menu et se lit avec l'entrée TRAILER.
# usage : tools/make_trailer.sh <video.mp4>
set -e
src="$1"
[ -f "$src" ] || { echo "usage: $0 <video>"; exit 1; }
mkdir -p assets/video
ffmpeg -y -v error -i "$src" -an -vf "scale=1280:720" -r 24 -q:v 5 -f mjpeg assets/video/trailer.mjpeg
ffmpeg -y -v error -i "$src" -vn -c:a libvorbis -q:a 5 assets/video/trailer.ogg
ls -la assets/video
