"""Explicit DeepSeek Chat Completions settings; no dotenv, I/O or API calls.

The sealed research profiles keep their original request bodies and hashes.
These options apply to the configurable SDK entry points only. Reasoning is
transport metadata, never a replacement for the final content/JSON protocol.
"""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class ThinkingConfig:
    enabled: bool = True
    effort: str = "high"

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("API_THINKING_ENABLED must be true/false or 1/0.")
        if type(self.effort) is not str or self.effort not in {"low", "high", "max"}:
            raise ValueError("API_REASONING_EFFORT must be low, high or max.")

    @classmethod
    def from_env(cls, values=None):
        values = os.environ if values is None else values
        enabled = values.get("API_THINKING_ENABLED", "true")
        effort = values.get("API_REASONING_EFFORT", "high")
        if not isinstance(enabled, str) or enabled.strip().lower() not in {"true", "false", "1", "0"}:
            raise ValueError("API_THINKING_ENABLED must be true/false or 1/0.")
        if not isinstance(effort, str):
            raise ValueError("API_REASONING_EFFORT must be low, high or max.")
        return cls(enabled.strip().lower() in {"true", "1"}, effort.strip().lower())


def thinking_options(model, *, config=None):
    """Return fresh SDK kwargs without changing a model, endpoint or budget."""
    if not isinstance(model, str) or not model.lower().startswith("deepseek-"):
        return {}
    config = ThinkingConfig.from_env() if config is None else config
    options = {"extra_body": {"thinking": {"type": "enabled" if config.enabled else "disabled"}}}
    if config.enabled:
        options["reasoning_effort"] = config.effort
    return options


def client_thinking_options(client, model):
    """Respect a bounded client's frozen configuration across timeout views."""
    config = getattr(client, "thinking_config", None)
    return thinking_options(model, config=config if isinstance(config, ThinkingConfig) else None)
