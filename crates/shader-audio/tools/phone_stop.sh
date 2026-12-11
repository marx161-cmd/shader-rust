#!/data/data/com.termux/files/usr/bin/bash
# DESC: (Termux, on the Pixel) stop the live audio analysis process (ShaderEditor falls back to its Java clock within 2 s).
for p in /proc/[0-9]*; do
  c=$(tr "\0" " " < "$p/cmdline" 2>/dev/null) || continue
  case "$c" in "$HOME/shader-audio/shader-audio"*) kill "${p#/proc/}" && echo "stopped ${p#/proc/}";; esac
done
