# Codex 与 Antigravity 通过 GitHub 交接

[1202plxt/VLN-Memory](https://github.com/1202plxt/VLN-Memory) 的 `main` 保存已整合版本。两个智能体在各自环境中读写同一个 Git 远端。需要用户启动各自的会话才能取回新提交。聊天、登录状态和本地文件不会自动同步。

首次使用请完成 [001 连接测试](001-link.md)。之后按任务编号交接，例子使用 `002`。

## 开工

在仓库根目录执行。先确认 origin 指向上述仓库，不要把含凭据的 URL 贴入日志。

```bash
git status --short --branch
git fetch origin
git log -1 --oneline origin/main
git branch -r --list 'origin/codex/*' 'origin/antigravity/*'
```

有未提交工作时先保护现场。只读审阅可以用 `git show`，无需切换分支。接新任务时从约定的基线创建自己的分支，例如 `git switch --no-track -c antigravity/002 origin/main`。若任务已经有分支，核对其提交后续用，避免重复创建。

## 交接

1. 每项任务指定一个修改方，另一方负责复核。避免两边同时改同一个文件。确认内容可以公开后，在 `VLN_docs/handoff/002-antigravity.md` 或 `002-codex.md` 按下方模板记录进度。
2. 只暂存本次任务文件，运行 `git diff --cached --stat` 和 `git diff --cached` 检查范围与隐私。按任务运行测试。Linux CPU 测试见[根目录说明](../../README.md)。
3. 获准后提交，推到自己的任务分支。例如在 Antigravity 分支执行 `git push -u origin HEAD:refs/heads/antigravity/002`。交给对方分支名和 `git rev-parse HEAD` 的结果。
4. 接收方先 fetch，核对分支和提交，再读记录与差异。若双方需要继续同一份改动，从已核对的对方提交创建自己的分支。通过 PR 审阅，合入 main 后双方再 fetch。

```bash
git fetch origin
git rev-parse origin/antigravity/002
git show origin/antigravity/002:VLN_docs/handoff/002-antigravity.md
git diff --stat origin/main...origin/antigravity/002
```

### 记录模板

```markdown
# 任务号与简短标题

- 负责人和接收方
- 基线提交与任务分支
- 已完成的改动及涉及文件
- 验证环境、命令和结果
- 尚未验证的内容与阻塞原因
- 下一步及验收条件
```

私有资料只留在本机或获准使用的私有存储。公开分支、提交信息和 PR 都对外可见。可在各自机器的 `.local/VLN_Handoff/` 放置同一份授权交接包的解压内容，按清单核对。该目录已忽略，新检出不会带上这些文件。
