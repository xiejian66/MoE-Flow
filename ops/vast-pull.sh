#!/usr/bin/env bash
# Manual download from WSL. Leave the sealed benchmark and its collector alone.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1-} == --ssh ]]; then
    # rsync passes the host alias first. Never attach a retry to a stale SSH master.
    shift
    alias_name=$1
    shift
    exec bash ops/rsync-ssh.sh "$alias_name" -S none "$@"
fi

if (( $# == 0 )) || [[ $1 == --status ]]; then
    unit=moe-h24-collect-20261211.service
    pid=$(systemctl --user show "$unit" -p MainPID --value 2>/dev/null || true)
    case $(ps -p "${pid:-0}" -o state= 2>/dev/null || true) in
        T|t) echo '后台定期同步已暂停。每轮结束后的独立回收不依赖此服务。' ;;
        ''|Z) echo '后台定期同步未运行。' ;;
        *) echo '后台定期同步进程在运行。' ;;
    esac
    if [[ -f runs/.timing-active ]]; then
        echo "正在压测 $(cat runs/.timing-active)，下载会等待。"
    elif ! flock -n runs/.network-io.lock true; then
        echo '项目正在使用网络，下载会等待。'
    fi
    if [[ -s runs/.last-collection ]]; then
        echo "后台上次成功同步全部目录的时间为 $(cat runs/.last-collection)"
    fi
    for receipt in runs/{formal,challenge,heldout,B4-recheck}-*/shutdown.json; do
        [[ ! -f $receipt ]] || echo "$(basename "$(dirname "$receipt")") 已完成停机回收。"
    done
    echo '补传单轮用 bash ops/vast-pull.sh 运行ID，同步全部实验结果用 bash ops/vast-pull.sh --all'
    exit 0
fi

opts=(-rtz --compress-level=3 --timeout=45 --partial-dir=.rsync-partial
      --exclude='*.pid' --exclude='*.safetensors' --exclude='*.so'
      --exclude='.rsync-partial/' --stats -e 'bash ops/vast-pull.sh --ssh')
[[ ! -t 1 ]] || opts+=(--info=progress2)
if (( $# != 1 )); then
    echo '请指定一个运行 ID 或 --all' >&2
    exit 2
elif [[ $1 == --all ]]; then
    echo '增量同步两处实验目录，按大小和修改时间跳过已有文件。'
elif [[ $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
    # A run's gateway, launch and worker directories all share its prefix.
    opts+=(--checksum --include="/$1/***" --include="/$1-*/***" --exclude='/*')
    echo "按内容校验并补传 $1 及其子任务。"
else
    echo '运行 ID 格式错误，请提供目录名，不带路径。' >&2
    exit 2
fi

export LC_ALL=C
deadline=$(python3 -c 'import datetime,json
with open("runs/frozen-01/contract.json") as f:
    end = json.load(f)["server_budget"]["server_until"]
print(int(datetime.datetime.fromisoformat(end).timestamp()))')
log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
exec 8>>runs/.network-io.lock
total=0
for tree in h24-20261211 high-concurrency-20261211; do
    delay=3
    waiting=0
    while true; do
        if (( EPOCHSECONDS >= deadline )); then
            echo "已到项目约定的服务器截止时间，未完成 $tree。" >&2
            exit 124
        fi
        if ! flock -n 8 || [[ -e runs/.timing-active ]]; then
            flock -u 8
            if (( waiting == 0 )); then
                echo '正在等待压测或其他下载释放网络，空闲后会自动继续。'
                waiting=1
            fi
            sleep 5
            continue
        fi
        waiting=0
        remaining=$((deadline - EPOCHSECONDS))
        (( remaining > 0 )) || exit 124
        echo "[$(date +%T)] $tree"
        rc=0
        timeout -k 5 "$remaining" rsync "${opts[@]}" "moe:/workspace/moe/$tree/runs/" runs/ 2>&1 | tee "$log" || rc=$?
        flock -u 8
        if (( rc == 0 )); then
            count=$(sed -n 's/^Number of files: .*reg: \([0-9,]*\).*/\1/p' "$log" | tr -d ,)
            total=$((total + ${count:-0}))
            break
        fi
        if grep -Eqi 'host key verification failed|host identification has changed|permission denied|no space left|disk quota exceeded|no such file or directory' "$log"; then
            exit "$rc"
        fi
        case $rc in
            10|12|19|24|30|35|255) ;;
            *) exit "$rc" ;;
        esac
        echo "传输中断（$rc），${delay} 秒后新建 SSH 连接继续。按 Ctrl+C 可暂停。" >&2
        sleep "$delay"
        delay=$((delay < 15 ? delay * 2 : 30))
    done
done
if (( total == 0 )); then
    echo '远端没有匹配的普通文件，请核对运行 ID。' >&2
    exit 1
fi
echo "同步成功，两处远端共匹配 $total 个普通文件，已保存到 $PWD/runs/"
