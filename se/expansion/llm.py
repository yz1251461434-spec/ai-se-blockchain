"""可选的大模型扩展器（OpenAI 兼容 chat/completions 接口）。

默认关闭：只有配置了环境变量才会启用，保证离线演示不受影响。

    set SE_LLM_API_KEY=sk-xxx
    set SE_LLM_BASE_URL=https://api.openai.com/v1   （可选，兼容本地 vLLM/Ollama）
    set SE_LLM_MODEL=gpt-4o-mini                    （可选）

安全提示：调用第三方 LLM 会把查询词发给模型提供方，与"密文检索不泄露
关键词"的目标冲突。生产环境应使用本地部署模型，或只让 LLM 扩展公共词表
中的概念、不发送用户原始敏感查询。报告"安全分析"一节会专门讨论这一点。
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import List

from .base import BaseExpander, Candidate

SYSTEM_PROMPT = (
    "你是领域术语扩展助手。给定一个中文关键词，输出最多 8 个语义相关或同义的词，"
    "必须是单个词或短语，不要解释。只输出 JSON 数组，例如 [\"血糖\",\"糖化血红蛋白\"]。"
)


class LLMExpander(BaseExpander):
    name = "llm"
    priority = 0.9

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: float = 10.0):
        self.api_key = api_key or os.environ.get("SE_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("SE_LLM_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.environ.get("SE_LLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout

    def is_available(self) -> bool:
        return bool(self.api_key)

    def expand(self, term: str) -> List[Candidate]:
        if not self.is_available():
            return []
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": term},
            ],
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            content = content[content.find("["): content.rfind("]") + 1]
            terms = json.loads(content)
        except Exception:
            return []                       # 网络/解析失败一律降级，不影响主流程
        out: List[Candidate] = []
        for t in terms[:8]:
            if isinstance(t, str) and t.strip() and t.strip() != term:
                out.append(Candidate(t.strip(), 0.8, self.name))
        return out
