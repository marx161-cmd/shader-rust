#!/data/data/com.termux/files/usr/bin/bash
# DESC: (Termux, on the Pixel; installed as ~/.termux/tasker/shader_audio_ensure.sh) start shader-audio if it is not
# running -- never a second one (ensure.sh checks /proc). Called by the Cybersyn profiles "ShaderAudioAutostart*"
# when ShaderEditor reports a music-hub feed stale while that shader is visible (SimFeed wake-up: external_trigger
# feed_<feed name>, at most every 15 s). 2026-11-25. Source: comrade ~/builds/crossplatform/shader-rust-musichub
# crates/music-hub/tools/phone/. Only a real start is logged (the trigger also fires while the hub switch is off).
out=$(bash "$HOME/shader-audio/ensure.sh" 2>&1)
case "$out" in
  *started*) printf '%(%F %T)T %s (Cybersyn feed wake-up)\n' -1 "$out" >> "$HOME/.shader/shader-audio.log" ;;
esac
exit 0
