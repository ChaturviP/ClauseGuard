import json
import ollama

from llm.config import CONFIG


class OllamaClient:
    def __init__(self, config=CONFIG):
        self.config = config
        self.client = ollama.Client(
            host=config.host,
            timeout=config.timeout
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        last_error = None

        for attempt in range(self.config.max_retries + 1):
            try:
                response = self.client.chat(
                    model=self.config.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    format="json",
                    options={
                        "temperature": self.config.temperature
                    }
                )

                result = json.loads(response.message.content)

                if not isinstance(result, dict):
                    raise ValueError("Expected a JSON object.")

                return result

            except Exception as exc:
                last_error = exc

        raise RuntimeError(
            f"Ollama generation failed: {last_error}"
        )