#!/usr/bin/env bash
set -euo pipefail
export GIT_PAGER=cat
export PYTHONDONTWRITEBYTECODE=1

publication_mode="${1:---push}"
case "$publication_mode" in
    --check|--push) ;;
    *)
        printf '用法 bash %s [--check | --push]\n' "${0##*/}" >&2
        exit 2
        ;;
esac

project_root=$(git -C "$(dirname -- "$0")" rev-parse --show-toplevel)
cd -- "$project_root"
runner_url=https://github.com/YiJia-Zhu/steer-opd-runner.git
runner_ssh_url=git@github.com:YiJia-Zhu/steer-opd-runner.git
research_remote=$(git remote get-url --push origin)
case "${research_remote%.git}" in
    https://github.com/YiJia-Zhu/steer_opd)
        runner_push_url="$runner_url"
        ;;
    git@github.com:YiJia-Zhu/steer_opd)
        runner_push_url="$runner_ssh_url"
        ;;
    *)
        printf '%s\n' 'origin 需要指向 YiJia-Zhu/steer_opd，请核对远端地址。' >&2
        exit 1
        ;;
esac

research_commit=$(git rev-parse --verify refs/heads/main)
printf '完整版 main %.12s\n' "$research_commit"
if [[ "$publication_mode" == --check ]]; then
    printf '%s\n' '当前为预览，上传请执行 bash push_both.sh。'
fi

research_git_options=()
if [[ -z "${GIT_SSH_COMMAND:-}" && -z "${GIT_SSH:-}" ]]; then
    publication_key="$HOME/.ssh/id_ed25519_steer_opd_github"
    publisher_ssh_command=$(git config --get core.sshCommand || true)
    if [[ -n "$publisher_ssh_command" ]]; then
        export GIT_SSH_COMMAND="$publisher_ssh_command"
    elif [[ -r "$publication_key" ]]; then
        printf -v quoted_key '%q' "$publication_key"
        # Use GitHub's SSH-over-443 endpoint without inheriting a host proxy.
        export GIT_SSH_COMMAND="ssh -F /dev/null -o HostName=ssh.github.com -p 443 -o BatchMode=yes -o ConnectTimeout=10 -o IdentitiesOnly=yes -i $quoted_key"
        if [[ "$research_remote" == https://* ]]; then
            research_git_options=(-c "url.git@github.com:YiJia-Zhu/steer_opd.git.insteadOf=$research_remote")
        fi
        runner_push_url="$runner_ssh_url"
        printf '%s\n' '使用本项目的 SSH 密钥直连 ssh.github.com:443'
    else
        export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10'
    fi
fi

remote_git() {
    local stage="$1" status=0
    shift
    printf '%s\n' "$stage"
    timeout --kill-after=5s 180s env GIT_TERMINAL_PROMPT=0 GCM_INTERACTIVE=never git "$@" || status=$?
    if (( status == 124 || status == 137 )); then
        printf '%s超时，请检查到 GitHub 的网络后重试。\n' "$stage" >&2
    elif (( status != 0 )); then
        printf '%s失败（退出码 %d）。\n' "$stage" "$status" >&2
    fi
    return "$status"
}

mkdir -p -- "$project_root/.runtime"
publication_work=$(mktemp -d "$project_root/.runtime/runner-update.XXXXXXXX")
trap 'rm -rf -- "$publication_work"' EXIT

export_dir="$publication_work/export"
printf '%s\n' '生成并校验最小脱敏 runner 快照'
python3 "$project_root/scripts/privacy/export_runner.py" "$research_commit" "$export_dir"

runner_checkout="$publication_work/runner"
remote_git '获取公开版 main' clone --progress --depth=1 --no-tags --filter=blob:none \
    --no-checkout --single-branch --branch main "$runner_push_url" "$runner_checkout"
# Replace the entire working tree with the verified sanitized export.
git -C "$runner_checkout" read-tree --empty
cp -a "$export_dir/." "$runner_checkout/"
git -C "$runner_checkout" add -A

python3 - "$export_dir" "$runner_checkout" <<'PY'
from pathlib import Path
import subprocess
import sys

source, checkout = map(Path, sys.argv[1:])
expected = {path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file()}
files = subprocess.check_output(["git", "-C", str(checkout), "ls-files", "-z"])
actual = {item for item in files.decode().split("\0") if item}
if expected != actual:
    raise SystemExit("Runner 暂存文件清单与脱敏导出不一致")
print(f"Runner 暂存校验通过，共 {len(actual)} 个文件")
PY

if git -C "$runner_checkout" diff --cached --quiet; then
    printf '%s\n' '公开版文件无变更。'
elif [[ "$publication_mode" == --check ]]; then
    git -C "$runner_checkout" diff --cached --name-status --no-renames
else
    git -C "$runner_checkout" \
        -c user.name='Runner Release' \
        -c user.email='YiJia-Zhu@users.noreply.github.com' \
        commit --quiet -m 'Publish sanitized runtime'
fi

if [[ "$publication_mode" == --push ]]; then
    remote_git '预检完整版写权限' "${research_git_options[@]}" push --dry-run origin "$research_commit:refs/heads/main"
    remote_git '预检公开版写权限' -C "$runner_checkout" push --dry-run "$runner_push_url" HEAD:refs/heads/main
    remote_git '上传完整版' "${research_git_options[@]}" push --progress origin "$research_commit:refs/heads/main"
    remote_git '上传公开版' -C "$runner_checkout" push --progress "$runner_push_url" HEAD:refs/heads/main
fi
