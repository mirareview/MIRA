import time

from openai import OpenAI


class OpenAICompatibleTextProvider:
    def __init__(self, api_key: str, base_url: str, model: str, verbose: bool = True):
        if not api_key:
            raise ValueError("MOONSHOT_API_KEY (or OPENAI_API_KEY/TEXT_API_KEY) is required")
        api_key.encode("ascii")
        self.model = model
        self.verbose = bool(verbose)
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def text_complete(self, prompt: str, temperature: float = 0.2) -> str:
        if self.verbose:
            print(f"    [TextLLM] model={self.model}", flush=True)
        model_low = self.model.lower()
        if "kimi-k2.6" in model_low:
            req_temperature = 0.6
            extra_body = {"thinking": {"type": "disabled"}}
        elif "deepseek-v4-" in model_low:
            req_temperature = temperature
            extra_body = {"thinking": {"type": "disabled"}}
        elif "kimi-k2.5" in model_low:
            req_temperature = 1.0
            extra_body = None
        else:
            req_temperature = temperature
            extra_body = None
        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=req_temperature,
                    extra_body=extra_body,
                )
                break
            except Exception as exc:
                if self.verbose:
                    print(
                        f"    [TextLLM] retry {attempt + 1}/3 after {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                if attempt >= 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return (resp.choices[0].message.content or "").strip()


class EchoTextProvider:
    """Tiny offline test double; not used for real runs."""

    model = "echo"

    def __init__(self, response: str = "{}"):
        self.response = response

    def text_complete(self, prompt: str, temperature: float = 0.2) -> str:
        del prompt, temperature
        return self.response
