"""Deterministic, dependency-free text normalization and search tokenization.

Chinese text is indexed as character bigrams. English words are indexed intact.
The store and a future vector/hybrid retriever can share these small helpers.
"""

import re
import unicodedata


_PARTS = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-z0-9]+(?:[_'-][a-z0-9]+)*")
_STOP_WORDS = frozenset(
    "a an and are as at be by do for from i in is it me my of on or that the "
    "this to was we what with you your user agent assistant said says "
    "need want help learn learning currently now have has had can will would should about please "
    "我是 我们 你们 他们 这个 那个 一个 什么 用户 自述 表示 认为 觉得 "
    "我的 你的 他的 她的 它的 需要 帮助 学习 情况 问题 进行 正在 已经 如何 关于 "
    "希望 目前 现在 最近 曾经 当时 "
    "怎么 请问 请你 可以 是否 记得 知道 告诉 你好 谢谢 记忆 之前".split()
)


def normalize(content: str) -> str:
    """Canonicalize spelling/spacing for exact deduplication, not meaning."""
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    text = unicodedata.normalize("NFKC", content).casefold()
    return re.sub(r"\s+", " ", text).strip(" \t\r\n。.!！?？;；,，:：")


def terms(content: str) -> tuple[str, ...]:
    """Return unique useful words and Chinese bigrams in deterministic order."""
    result = []
    seen = set()
    for part in _PARTS.findall(normalize(content)):
        if "\u3400" <= part[0] <= "\u9fff":
            candidates = [part] if len(part) == 1 else (
                part[index:index + 2] for index in range(len(part) - 1)
            )
        else:
            candidates = [part]
        for term in candidates:
            if term not in _STOP_WORDS and term not in seen:
                seen.add(term)
                result.append(term)
    return tuple(result)
