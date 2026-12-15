# Growing Agent

[English](README.md) · [贡献指南](CONTRIBUTING.md) · [数据与安全](SECURITY.md) · [MIT 许可证](LICENSE)

**改正一条记忆后，模型还会从旧对话里读到错误答案吗？**

Growing Agent 用 Python 和 SQLite 研究这个问题。程序会记录回复用过哪些记忆。纠正记忆时，它可以把引用了旧内容的整轮对话排除在后续上下文之外，同时保留原始记录供核对。

这是开发中的独立对话版。它包含聊天、长期记忆、反思和证据检查。项目希望弄清楚经历如何影响后续行为，现有测试只能验证程序的处理规则，不能证明模型已经形成人格或具备意识。

## 先试一次，无需密钥

在项目根目录打开终端，用 Python 3.14 运行下面的命令。它只用 Python 自带的功能。

```powershell
python -B -S demo.py
```

[演示程序](demo.py)会在临时数据库里写入两轮虚构对话。你会看到以下变化。

| 操作 | 可观察的结果 |
| --- | --- |
| 先做一道数学题，再问天文社在哪里集合 | 检索结果是图书馆 |
| 把地点纠正为天文台，关闭数据库再打开 | 重新查询只得到天文台 |
| 对照原始记录和可供聊天使用的历史 | 原始记录仍有两轮，后续聊天只能看到与纠正无关的数学题 |
| 让程序忘掉修正后的地点 | 两个地点都不会被检索出来 |

演示直接显示检索结果，不调用模型。每一步都有自动检查，结束时会清理临时目录。

## 在 Windows 上运行离线测试

在项目根目录打开 PowerShell。第一行建立单独的 Python 环境，第二行联网安装依赖，第三行运行测试。测试只用合成材料，无需创建 `.env`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -t . -v
```

只想检查旧对话是否可能带回已忘记的信息，可以单独运行这一组。

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v tests.test_recall_privacy
```

## 可选的联网聊天

**普通聊天会把输入和部分历史发给你配置的模型服务，可能产生费用。** 先用虚构内容，在新目录里试。不要复制任何旧数据库。

1. 完成依赖安装。如果尚无 `.env`，将 [`.env.example`](.env.example) 复制一份并改名为 `.env`。只编辑这份本地副本。
2. 将 `API_BASE_URL` 填成你信任的 HTTPS 接口基础地址，`API_MODEL` 填支持流式 Chat Completions 的模型名，`API_KEY` 填自己的密钥。系统已设置的同名环境变量优先。
3. 运行 `.\.venv\Scripts\python.exe -B chat.py`。启动横幅沿用早期聊天界面的版本名。`/help` 查看命令，`/new` 新建会话并保留旧记录，`/exit` 退出。
4. 示例配置先关闭长期记忆和反思。想试记忆时，改成 `MEMORY_ENABLED=true` 并重启。输入 `/remember 天文社在图书馆集合`，再用 `/memories` 找到编号。输入 `/correct 编号 天文社在天文台集合`，把“编号”换成实际数字。
5. 开启记忆后，默认积累 8 轮待处理对话可触发额外的模型请求。想手动试反思时，改成 `REFLECTION_MODE=manual`，重启并输入 `/reflect`。提取记忆和反思需要模型能按指定格式返回结果。

聊天记录写入本机 `data/agent.db`。关闭长期记忆也会保存对话。`/forget` 会使相关记忆失效，备份和服务商已经收到的内容不会随之删除。请勿上传真实配置、聊天、数据库或日志。

## 从哪里读代码

- [对话保存](conversation_store.py)和[聊天入口](chat.py)负责记录完整对话。
- [记忆存储](memory_store.py)和[历史检索](conversation_recall.py)处理来源、纠正和遗忘。可对照[隐私测试](tests/test_recall_privacy.py)阅读。
- [证据检查](atomic_claims.py)和[版本记录](growth_store.py)用于追溯某个行为判断如何形成或被修订。
- [行为评估](behavior_evaluation.py)可在不同上下文条件下比较回复。先看[模拟服务测试](tests/test_behavior_harness.py)。

独立版不提供私人实验数据、自动行动、外部社交批次、视觉实验或原实例的运维工具。请从空数据库开始。严格只读诊断依赖 Windows，部分测试要求磁盘支持硬链接。
