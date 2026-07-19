"""
llm.py - Ollama chat LLM wrapper.

kotaemon approach (libs/.../llms/):
  - BaseLLM defines invoke, stream, ainvoke, astream, to_langchain_format
  - ChatLLM implementations: OpenAI, EndpointBased, LlamaCpp, etc.
  - PromptTemplate class for templating
  - In QA pipelines, they build list of messages [SystemMessage, HumanMessage...]
    and call self.llm.stream(messages)

Our minimal approach:
  - OllamaLLM calls local Ollama /api/chat (OpenAI-compatible-ish but simpler)
  - No API key, no cloud
  - Supports non-stream and streaming via generator
  - Simple prompt building

Ollama chat API:
  POST /api/chat
  {
    "model": "phi4-mini",
    "messages": [{"role": "user", "content": "..."}],
    "stream": false,
    "options": {"temperature": 0.2}
  }
"""

from typing import List, Dict, Iterator, Union
import json
import requests

from .document import Document


class PromptTemplate:
    """
    Tiny template like kotaemon's PromptTemplate.
    """

    def __init__(self, template: str):
        self.template = template

    def populate(self, **kwargs) -> str:
        return self.template.format(**kwargs)


# Default QA prompt - inspired by kotaemon's DEFAULT_QA_TEXT_PROMPT
DEFAULT_QA_PROMPT = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Give a concise answer with explanation.

Context:
{context}

Question: {question}

Answer:"""


class OllamaLLM:
    """
    Local LLM via Ollama. Like kotaemon's ChatLLM but only Ollama.
    """

    def __init__(
        self,
        model: str = "phi4-mini",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.2,
        num_ctx: int = 4096,
        system_prompt: str = "",
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.system_prompt = system_prompt

    def _build_messages(self, prompt: str, system: str = "") -> List[Dict[str, str]]:
        messages = []
        if system or self.system_prompt:
            messages.append({"role": "system", "content": system or self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _call(self, messages: List[Dict[str, str]], stream: bool = False) -> Union[str, Iterator[str]]:
        """
        Raw call to Ollama. Returns full text if stream=False,
        or iterator of tokens if stream=True.
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }

        if not stream:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            # {"message": {"content": "..."} ...}
            return data.get("message", {}).get("content", "")

        # Streaming case
        def gen():
            with requests.post(url, json=payload, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                        content = chunk.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if chunk.get("done"):
                            break
                    except Exception:
                        continue

        return gen()

    def invoke(self, prompt: str, **kwargs) -> Document:
        """Non-streaming call like kotaemon's llm.invoke() -> Document"""
        system = kwargs.get("system_prompt", "")
        messages = self._build_messages(prompt, system=system)
        text = self._call(messages, stream=False)
        return Document(text=text)

    def stream(self, prompt: Union[str, List[Dict[str, str]]], **kwargs) -> Iterator[Document]:
        """
        Streaming generator like kotaemon's llm.stream() -> Iterator[Document].
        Each yielded Document has incremental text in .text and .content.

        Prompt can be str or list of messages (to match kotaemon style).
        """
        if isinstance(prompt, str):
            system = kwargs.get("system_prompt", "")
            messages = self._build_messages(prompt, system=system)
        else:
            # Assume already messages list (kotaemon style)
            # Convert from our Document messages if needed
            messages = []
            for m in prompt:
                if isinstance(m, dict):
                    messages.append(m)
                elif hasattr(m, "content"):
                    # Handle kotaemon-like HumanMessage/SystemMessage
                    role = "user"
                    if m.__class__.__name__ == "SystemMessage":
                        role = "system"
                    elif m.__class__.__name__ == "AIMessage":
                        role = "assistant"
                    content = m.content
                    # Handle multimodal content list
                    if isinstance(content, list):
                        # Extract text parts
                        text_parts = [c.get("text", "") for c in content if c.get("type") == "text"]
                        content = " ".join(text_parts)
                    messages.append({"role": role, "content": str(content)})
                else:
                    messages.append({"role": "user", "content": str(m)})

        full = ""
        for token in self._call(messages, stream=True):  # type: ignore
            full += token
            yield Document(text=token, content=token, metadata={"full": full})

        # Final doc with full text
        # In kotaemon they yield incremental then return final Document

    def __call__(self, prompt: str, **kwargs) -> Document:
        return self.invoke(prompt, **kwargs)

    def run(self, prompt: str, **kwargs) -> Document:
        return self.invoke(prompt, **kwargs)
