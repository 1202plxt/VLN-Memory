# 001 首次连接测试

测试标识为 `VLN-LINK-001`。目标是让 Codex 可以从 GitHub 读到 Antigravity 的回执。用一次空提交测试写权限，无需上传本地项目。公开提交会显示 Git 作者信息，请先确认已配置合适的提交身份。

## Antigravity 端

仅在用户要求连接时执行。Windows 上建议在独立目录检出，保留原有项目目录。已有正确检出时直接进入仓库，跳过克隆。首次克隆命令如下。

```bash
git clone https://github.com/1202plxt/VLN-Memory.git VLN-Memory-sync
cd VLN-Memory-sync
```

确认 origin 指向上述仓库。逐条执行，任一步失败就停止。检查工作区干净、远端无同名分支、任务文件包含上述标识。若已有回执，报告其提交即可，避免重复推送。

```bash
git status --porcelain
git fetch origin
git ls-remote --heads origin refs/heads/antigravity/link-001
git show origin/main:VLN_docs/handoff/001-link.md
git switch --no-track -c antigravity/link-001 origin/main
git status --porcelain
git commit --allow-empty -m "ACK VLN-LINK-001"
git diff --exit-code HEAD~1 HEAD
git push -u origin HEAD:refs/heads/antigravity/link-001
git rev-parse HEAD
git ls-remote --heads origin refs/heads/antigravity/link-001
```

两次 status 均应无输出。末两条命令的提交哈希应一致。若 GitHub 需要授权，在本机通过 Git Credential Manager 或 GitHub CLI 登录，不要在聊天中发送令牌。Windows 若未启用符号链接仍可完成纯 Git 测试，仿真与模型导入请用支持符号链接的 Linux 环境。

## Codex 端

收到用户的检查请求后，在现有仓库内读取回执。

```bash
git fetch origin refs/heads/antigravity/link-001:refs/remotes/origin/antigravity/link-001
git log -1 --format="%H %P %s" origin/antigravity/link-001
git show origin/antigravity/link-001~1:VLN_docs/handoff/001-link.md
git diff --exit-code origin/antigravity/link-001~1 origin/antigravity/link-001
```

核对回执 SHA、唯一父提交中的任务标识、提交标题 `ACK VLN-LINK-001` 和空差异。测试通过后无需合并测试分支。这个检查验证 Git 读写链路，不能认证操作者身份。
