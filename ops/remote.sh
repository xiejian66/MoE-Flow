#!/usr/bin/env bash
set -eu
# Use a private SSH config alias. No host, port or key is supplied by this repository.
: "${MOE_SSH_HOST:?Set MOE_SSH_HOST to your own trusted SSH config alias}"
[[ "$MOE_SSH_HOST" =~ ^[A-Za-z0-9_][A-Za-z0-9._-]*$ ]] || exit 2
args=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=45
      -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/moe-study-%C" -o ControlPersist=300
      -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
if [[ -n "${MOE_SOCKS_PORT:-}" ]]; then
  [[ $MOE_SOCKS_PORT =~ ^[0-9]{1,5}$ ]] && (( 10#$MOE_SOCKS_PORT > 0 && 10#$MOE_SOCKS_PORT <= 65535 )) || exit 2
  args+=(-o "ProxyCommand=nc -X 5 -x 127.0.0.1:$MOE_SOCKS_PORT %h %p")
fi
if [[ ${1-} == --tunnel ]]; then
  shift
  route=socks
  if [[ ${1-} == --direct-project-route ]]; then
    route=direct
    shift
  fi
  # The development crossover uses private ports and supplies its own SSH mode.
  choice=$(dirname "${BASH_SOURCE[0]}")/../runs/WSL-model-transport-01/choice.json
  if [[ $# == 2 && $1 == -L && $2 == 127.0.0.1:18000:127.0.0.1:8000 && -s "$choice" ]]; then
    mode=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["mode"])' "$choice")
    route=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("route","socks"))' "$choice")
    case "$mode" in
      plain)      compression=no ;;
      compressed) compression=yes ;;
      *) exit 2 ;;
    esac
    set -- -v -o "Compression=$compression" "$@"
    # Keep algorithm negotiation and errors in the journal, excluding SSH debug metadata.
    exec 2> >(LC_ALL=C sed -u -n -e '/^debug1: kex: .*compression:/p' -e '/^debug[123]:/d' -e 'p' >&2)
  fi
  case "$route" in
    direct) args=(-o ProxyCommand=none "${args[@]}") ;;
    socks) ;;
    *) exit 2 ;;
  esac
  printf 'Project SSH route=%s\n' "$route" >&2
  soft=$(ulimit -Sn)
  hard=$(ulimit -Hn)
  target=8192
  if [[ $hard != unlimited && $hard -lt $target ]]; then target=$hard; fi
  if [[ $soft != unlimited && $soft -lt $target ]]; then ulimit -Sn "$target"; fi
  printf 'Tunnel nofile before=%s after=%s hard=%s\n' "$soft" "$(ulimit -Sn)" "$hard" >&2
  exec ssh -o ControlMaster=no -o ControlPath=none "${args[@]}" -o ExitOnForwardFailure=yes -NT "$@" "$MOE_SSH_HOST"
fi
exec ssh "${args[@]}" "$MOE_SSH_HOST" "$@"
