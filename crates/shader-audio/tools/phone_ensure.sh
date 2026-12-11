#!/data/data/com.termux/files/usr/bin/bash
# DESC: (Termux, on the Pixel) start the live audio analysis (~/shader-audio/shader-audio) if it is not running.
# It sleeps unless a reader (ShaderEditor's beat clock in Rust mode) says hello. Never starts a second one.
# Stop: bash ~/shader-audio/stop.sh. Log: ~/.shader/shader-audio.log. Plan: comrade shader-backdrop/AUDIO_RUST_HANDOFF.md.
for p in /proc/[0-9]*; do
  c=$(tr "\0" " " < "$p/cmdline" 2>/dev/null) || continue
  case "$c" in "$HOME/shader-audio/shader-audio"*) echo "shader-audio already running (${p#/proc/})"; exit 0;; esac
done
mkdir -p ~/.shader
setsid nohup "$HOME/shader-audio/shader-audio" >> ~/.shader/shader-audio.log 2>&1 < /dev/null &
echo "shader-audio started"
