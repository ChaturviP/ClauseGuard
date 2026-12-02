from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    model: str = "qwen2.5:7b"
    host: str = "http://localhost:11434"
    temperature: float = 0.2
    timeout: int = 180
    max_retries: int = 2

    # Initial integration setting.
    simplify_all_clauses: bool = True


CONFIG = LLMConfig()