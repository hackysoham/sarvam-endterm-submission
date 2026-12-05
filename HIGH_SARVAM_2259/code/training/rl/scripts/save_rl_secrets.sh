#!/usr/bin/env bash
# Run ONCE on the cluster LOGIN node, by you (hidden input): writes ~/.rl_secrets (mode 600).
#   HF_TOKEN_MAIN    = team2-2-59 token (READ team2-2-59/sarvam-midterm-dataset)
#   HF_TOKEN_RESULTS = team2-2-59/sarvam_endterm_model token   (CREATE + WRITE the private repo team2-2-59/sarvam_endterm_model)
# Tokens are never echoed, logged or uploaded. Re-run to replace them.
set -euo pipefail
umask 077
out="$HOME/.rl_secrets"

ask() {
  local var="$1" prompt="$2" value=""
  while [ -z "$value" ]; do
    read -r -s -p "$prompt: " value
    echo
    value="$(printf '%s' "$value" | tr -d '[:space:]')"
    case "$value" in
      hf_*) ;;
      *) echo "  that does not look like a Hugging Face token (hf_...); try again"; value="" ;;
    esac
  done
  printf -v "$var" '%s' "$value"
}

ask HF_TOKEN_MAIN "team2-2-59 token (read the dataset)"
ask HF_TOKEN_RESULTS "team2-2-59/sarvam_endterm_model token (write the results repo)"

tmp="$(mktemp "$HOME/.rl_secrets.XXXXXX")"
{
  echo "# written by rl_job/scripts/save_rl_secrets.sh on $(date '+%Y-%m-%d %H:%M')"
  printf "export HF_TOKEN_MAIN='%s'\n" "$HF_TOKEN_MAIN"
  printf "export HF_TOKEN_RESULTS='%s'\n" "$HF_TOKEN_RESULTS"
} > "$tmp"
chmod 600 "$tmp"
mv "$tmp" "$out"
unset HF_TOKEN_MAIN HF_TOKEN_RESULTS
echo "saved $out (mode $(stat -c %a "$out")). Usernames are verified by scripts/setup_env.sh."
