#!/usr/bin/env bash
set -euo pipefail
export GIT_PAGER=cat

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

# Start from the remote runner history and remove retired files on updates.
mkdir -p -- "$project_root/.runtime"
publication_work=$(mktemp -d "$project_root/.runtime/runner-update.XXXXXXXX")
trap 'rm -rf -- "$publication_work"' EXIT
runner_archive="$publication_work/runner.tar"
opd_data=data/opd/n1024_all_train_seed42_v1
mapfile -t publication_extras < <(git ls-tree -r --name-only "$research_commit" -- \
    assets/datasets/.gitkeep assets/models/.gitkeep \
    "$opd_data/questions_source.json" "$opd_data/train_ids.json" \
    "$opd_data/README.txt" "$opd_data/LICENSE")
printf '%s\n' '生成公开版文件快照'
git archive --format=tar --output="$runner_archive" "$research_commit" -- \
    .gitignore src scripts runtime configs assets/metadata/Qwen3.5-35B-A3B \
    ref/easysteer_runtime/manifest.json ref/implementation_sources/rethinking_comparison.json \
    "${publication_extras[@]}"

runner_checkout="$publication_work/runner"
remote_git '获取公开版 main' clone --progress --depth=1 --no-tags --filter=blob:none \
    --no-checkout --single-branch --branch main "$runner_push_url" "$runner_checkout"
# The archive replaces the whole tree, so the old checkout and its blobs are unnecessary.
git -C "$runner_checkout" read-tree --empty
tar -xf "$runner_archive" -C "$runner_checkout" \
    --exclude='scripts/migrate_to_186.sh' \
    --exclude='scripts/backup_static_sv.sh' \
    --exclude='scripts/migrate_ablation_outputs.py' \
    --exclude='scripts/register_ablation_artifacts.py' \
    --exclude='scripts/validate_package.py'
cat > "$runner_checkout/README.md" <<'README'
# Steering-assisted OPD Runner

项目使用 Python 3.12。激活提取和教师评分使用 EasySteer，OPD 训练使用独立的 veRL 环境。按本机 NVIDIA 驱动选择兼容的 PyTorch、vLLM 和 CUDA 工具链。EasySteer 的固定版本见[源码清单](ref/easysteer_runtime/manifest.json)。

在[配置模板](configs/ablation.json)中设置 EasySteer 解释器及本地模型、数据路径。CPU 编排和训练解释器可用 `STEER_OPD_PYTHON` 指定。

准备好环境和所需数据后，运行 `bash scripts/run_ablation.sh --check` 预览配置。
README

git -C "$runner_checkout" add -A
python3 - "$runner_checkout" <<'PY'
from pathlib import Path
import re
import subprocess
import sys

root = Path(sys.argv[1])
listing = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z'])
sensitive_suffixes = {'.md', '.pdf', '.pem', '.key', '.log', '.pt', '.safetensors'}
credential_pattern = re.compile(
    rb'-----BEGIN (?:OPENSSH|RSA|EC|DSA|ENCRYPTED) PRIVATE KEY-----'
    rb'|gh[pours]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}'
)
paths = [root / item.decode() for item in listing.split(b'\0') if item]
for path in paths:
    blocked_suffix = path.suffix.lower() in sensitive_suffixes and path != root / 'README.md'
    blocked = path.is_symlink() or blocked_suffix or path.name.startswith('.env')
    if blocked or credential_pattern.search(path.read_bytes()):
        raise SystemExit(f'公开版含需要审查的文件 {path.relative_to(root)}')
print(f'公开版文件检查通过，共 {len(paths)} 个文件')
PY

if git -C "$runner_checkout" diff --cached --quiet; then
    printf '%s\n' '公开版文件无变更。'
elif [[ "$publication_mode" == --check ]]; then
    git -C "$runner_checkout" diff --cached --name-status --no-renames
else
    git -C "$runner_checkout" \
        -c user.name="$(git config user.name)" \
        -c user.email="$(git config user.email)" \
        commit --quiet -m 'Update runner'
fi

if [[ "$publication_mode" == --push ]]; then
    remote_git '预检完整版写权限' "${research_git_options[@]}" push --dry-run origin "$research_commit:refs/heads/main"
    remote_git '预检公开版写权限' -C "$runner_checkout" push --dry-run "$runner_push_url" HEAD:refs/heads/main
    remote_git '上传完整版' "${research_git_options[@]}" push --progress origin "$research_commit:refs/heads/main"
    remote_git '上传公开版' -C "$runner_checkout" push --progress "$runner_push_url" HEAD:refs/heads/main
fi
