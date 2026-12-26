import re
import subprocess

import ollama
from pydantic_ai import BinaryContent
from pydantic_ai.exceptions import AgentRunError, UnexpectedModelBehavior
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider

from .errors import AppError

DEFAULT_MODEL = "gemma4:26b-nvfp4"
URL = "http://127.0.0.1:11434"


class NoUsableReply(AppError):
    """The model answered, but never with something usable. Optional work can go on without it."""


class LocalModel:
    """An installed Ollama model that the agents run on."""

    def __init__(self, name):
        self.server = ollama.Client(URL)
        try:
            installed = {m.model: m.size for m in self.server.list().models}
            self.name = next((n for n in (name, f"{name}:latest") if n in installed), None)
            if not self.name:
                raise AppError(
                    f"model {name} is not installed (installed: {', '.join(installed) or 'none'}). "
                    f"Run: ollama pull {name}"
                )

            capabilities = self.server.show(self.name).capabilities or []
        except ConnectionError as exc:
            raise AppError("Ollama is not running, open the app or run: ollama serve") from exc

        if "completion" not in capabilities:
            raise AppError(f"model {self.name} cannot write text")

        self.size = installed[self.name]
        self.vision = "vision" in capabilities
        self.thinking = "thinking" in capabilities
        self.before_first_call = None
        self.model = OllamaModel(self.name, provider=OllamaProvider(base_url=f"{URL}/v1"))

    def ask(self, agent, prompt, language="", image=None, attempts=2):
        """Run one agent and return its typed output."""
        content = [prompt, BinaryContent(image, media_type="image/jpeg")] if image else prompt
        if self.before_first_call:
            warn, self.before_first_call = self.before_first_call, None
            warn()

        # A repeated request would start a slow reply again from zero.
        settings = {"timeout": 1800, "max_retries": 0, "thinking": None}
        if self.thinking:
            # Pydantic AI sends its own "thinking" setting only for the models that it knows.
            # Allowed to think, it goes on for minutes until the limit. The agents plan in their
            # answers instead.
            settings["openai_reasoning_effort"] = "none"

        for _ in range(attempts):
            try:
                result = agent.run_sync(
                    content, model=self.model, deps=language, model_settings=settings
                )
            except UnexpectedModelBehavior as exc:
                error = exc
                continue
            except AgentRunError as exc:
                raise AppError(f"Ollama: {exc}") from exc

            if result.response.finish_reason != "length":
                return result.output

            error = "the reply was cut at the length limit"

        raise NoUsableReply(f"{self.name} gave no usable reply: {error}")

    def memory_shortfall(self):
        """Gigabytes missing to run the model without swapping, or 0."""
        try:
            if any(m.model == self.name for m in self.server.ps().models):
                return 0
        except ConnectionError as exc:
            raise AppError("Ollama stopped, start it and run the command again") from exc

        out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
        percent = re.search(r"free percentage: (\d+)%", out)
        if not percent:
            return 0

        total = int(
            subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        )
        free = total * int(percent[1]) / 100
        return max(0, round((self.size * 1.15 - free) / 1e9, 1))

    def unload(self):
        try:
            self.server.generate(self.name, keep_alive=0)
        except (ConnectionError, ollama.ResponseError):
            pass
