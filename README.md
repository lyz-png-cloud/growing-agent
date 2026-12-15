# Growing Agent

[简体中文](README.zh-CN.md) · [Contributing](CONTRIBUTING.md) · [Privacy and security](SECURITY.md) · [MIT](LICENSE)

**What happens to yesterday's answer when you correct the memory it came from?**

Growing Agent is a Python and SQLite research project for tracing how earlier conversations shape later replies. It records which memories a reply used, so a correction can also remove the dependent exchange from future chat context. The original conversation and the context eligible for reuse can be inspected separately.

**Development preview.** This standalone edition focuses on dialogue, memory and evidence-backed reflection. The interactive command line is primarily in Chinese.

## Try a correction in 10 seconds

From the repository root, run this with Python 3.14. No account, model, API key or package installation is needed.

```shell
python -B -S demo.py
```

```text
Where does the astronomy club meet?
Before correction: The astronomy club meets in the library.
After reopening:   The astronomy club meets in the observatory.
History: both turns preserved. Chat context: only the math turn remains.
After forgetting: no matching memories.
```

[The demo](demo.py) writes two synthetic exchanges to a temporary SQLite database. A math answer uses no club memory. The second answer comes directly from the retriever. After a correction and a database restart, the demo checks that only the first exchange remains eligible as chat history. It then marks the replacement forgotten and checks that neither answer comes back. The temporary directory is removed on exit.

## Explore the implementation

| Question | Start here | A check you can run |
| --- | --- | --- |
| Can a partial streamed reply become history? | [Conversation storage](conversation_store.py) and [chat loop](chat.py) | [Conversation tests](tests/test_conversation_store.py) |
| Can an old answer reappear through a later conversation? | [Memory storage](memory_store.py) and [history recall](conversation_recall.py) | [Recall and privacy tests](tests/test_recall_privacy.py) |
| What evidence supports a proposed behavior? | [Claim validation](atomic_claims.py) and [version history](growth_store.py) | [Evidence tests](tests/test_atomic_storage.py) |
| How can I compare responses with different context? | [Behavior evaluation](behavior_evaluation.py) | [Synthetic evaluation](tests/test_behavior_harness.py) |

The project distinguishes statements, observations and hypotheses. A fluent self-description or a passing regression test cannot establish that an agent has developed a stable personality. The evaluation code is meant to help researchers inspect that question.

## Run the offline tests

The tested setup is Windows, Python 3.14 and a local filesystem with SQLite and hard-link support. In PowerShell, create a clean environment once and run the suite.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -t . -v
```

Package installation needs access to a package index. The tests use synthetic inputs and temporary databases. Leave `.env` absent. For a focused check, replace `discover -s tests -t . -v` with `-v tests.test_recall_privacy`. Strict read-only database diagnostics depend on Windows.

## Optional live chat

Run the demo first. Live chat sends input and eligible context to a provider you choose. This can cost money. Start with fictional data and a fresh checkout.

1. After installing the dependencies above, copy [`.env.example`](.env.example) to `.env` if that file does not already exist.
2. Set `API_BASE_URL` to a trusted HTTPS Chat Completions endpoint base URL, `API_MODEL` to a supported streaming model, and `API_KEY` to your own credential. Existing process variables take precedence.
3. Run `.\.venv\Scripts\python.exe -B chat.py`. Use `/help` for commands, `/new` for another conversation and `/exit` to close. The startup banner identifies the earlier chat interface.
4. The example configuration disables long-term memory and reflection. To try memory commands, set `MEMORY_ENABLED=true` and restart. Use `/remember The astronomy club meets in the library.`, then `/memories` to get its ID. Use `/correct ID The astronomy club meets in the observatory.` with that ID. Automatic extraction can make additional requests after eight pending turns. To try `/reflect`, set `REFLECTION_MODE=manual` and restart. Extraction and reflection require compatible structured responses.

**Local data persists.** Chat saves exchanges in `data/agent.db` even with long-term memory disabled. Starting a new conversation keeps older records. Forgetting a memory affects retrieval and does not erase backups or provider copies. See [SECURITY.md](SECURITY.md).

## Scope

This is a standalone snapshot of a larger development project. It omits private conversations, historical experiments, autonomous sessions, external social batches, live operator tooling and visual experiments. The included [research helpers](research/growth_causality/) can classify previously recorded outcomes without executing tools. Use a new database. Do not point this edition at an existing research instance.

Contributions with small, fictional examples of stale recall, missing evidence or incorrect attribution are especially useful. See [CONTRIBUTING.md](CONTRIBUTING.md).
