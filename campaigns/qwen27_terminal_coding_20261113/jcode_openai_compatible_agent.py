from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

IN_CONTAINER_HOME = "/tmp/jcode-home"
IN_CONTAINER_RUNTIME = "/tmp/jcode-runtime"
IN_CONTAINER_INPUT = "/tmp/jcode-input"
IN_CONTAINER_OUTPUT = "/tmp/jcode-output"
IN_CONTAINER_BINARY = "/usr/local/bin/jcode"
IN_CONTAINER_CA_BUNDLE = f"{IN_CONTAINER_HOME}/ca-certificates.crt"


def _required_file(env_name: str) -> Path:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        raise RuntimeError(f"{env_name} is required")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{env_name} does not point to a file: {path}")
    return path


def _ca_bundle() -> Path:
    for raw in (
        os.environ.get("JCODE_HARBOR_CA_BUNDLE"),
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/ca-certificates/extracted/tls-ca-bundle.pem",
    ):
        if raw and Path(raw).is_file():
            return Path(raw).resolve()
    raise FileNotFoundError("No CA certificate bundle found")


JCODE_BINARY = _required_file("JCODE_HARBOR_BINARY")
CA_BUNDLE = _ca_bundle()
API_BASE = os.environ.get("TB_API_BASE", "").rstrip("/")
API_KEY = os.environ.get("TB_API_KEY", "")
if not API_BASE or not API_KEY:
    raise RuntimeError("TB_API_BASE and TB_API_KEY are required")


def _load_final_payload(output_dir: Path) -> dict[str, Any] | None:
    result_path = output_dir / "result.json"
    if result_path.exists() and result_path.read_text().strip():
        return json.loads(result_path.read_text())
    events_path = output_dir / "events.ndjson"
    if not events_path.exists():
        return None
    final_done: dict[str, Any] | None = None
    for line in events_path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "done":
            final_done = event
    if final_done is None:
        return None
    payload = {
        "session_id": final_done.get("session_id"),
        "provider": final_done.get("provider"),
        "model": final_done.get("model"),
        "text": final_done.get("text", ""),
        "usage": final_done.get("usage") or {},
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


class JcodeOpenAICompatibleAgent(BaseAgent):
    def __init__(self, logs_dir: Path, model_name: str | None = None, *args, **kwargs):
        super().__init__(logs_dir, model_name, *args, **kwargs)
        raw_model = model_name or os.environ.get("TB_MODEL", "")
        self._model = raw_model.split("/", 1)[-1]
        if not self._model:
            raise RuntimeError("A model name is required")

    @staticmethod
    def name() -> str:
        return "jcode-openai-compatible"

    def version(self) -> str | None:
        return "v1"

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec(
            f"mkdir -p {IN_CONTAINER_HOME} {IN_CONTAINER_RUNTIME} {IN_CONTAINER_INPUT} "
            f"{IN_CONTAINER_OUTPUT} /usr/local/bin",
            timeout_sec=30,
        )
        await environment.upload_file(JCODE_BINARY, IN_CONTAINER_BINARY)
        await environment.exec(f"chmod +x {IN_CONTAINER_BINARY}", timeout_sec=30)
        await environment.upload_file(CA_BUNDLE, IN_CONTAINER_CA_BUNDLE)

        config = self.logs_dir / "config.toml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            "[provider]\n"
            "default_provider = \"bench\"\n"
            f"default_model = {json.dumps(self._model)}\n\n"
            "[providers.bench]\n"
            "type = \"openai-compatible\"\n"
            f"base_url = {json.dumps(API_BASE)}\n"
            "api_key_env = \"BENCH_API_KEY\"\n"
            f"default_model = {json.dumps(self._model)}\n\n"
            "[[providers.bench.models]]\n"
            f"id = {json.dumps(self._model)}\n"
            "context_window = 16384\n"
        )
        await environment.upload_file(config, f"{IN_CONTAINER_HOME}/config.toml")

        version = await environment.exec(
            f"{IN_CONTAINER_BINARY} --quiet --no-update --no-selfdev version --json",
            env={
                "HOME": IN_CONTAINER_HOME,
                "JCODE_HOME": IN_CONTAINER_HOME,
                "JCODE_RUNTIME_DIR": IN_CONTAINER_RUNTIME,
                "JCODE_NO_TELEMETRY": "1",
                "SSL_CERT_FILE": IN_CONTAINER_CA_BUNDLE,
            },
            timeout_sec=60,
        )
        (self.logs_dir / "setup_version.json").write_text(version.stdout or "")
        (self.logs_dir / "setup_version.stderr.txt").write_text(version.stderr or "")
        if version.return_code != 0:
            raise RuntimeError(f"jcode setup failed with {version.return_code}")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        instruction_path = self.logs_dir / "instruction.txt"
        instruction_path.write_text(instruction)
        await environment.upload_file(instruction_path, f"{IN_CONTAINER_INPUT}/instruction.txt")

        result = await environment.exec(
            command=(
                'set -e; workdir="${JCODE_TASK_WORKDIR:-}"; '
                'if [ -z "$workdir" ]; then if [ -d /app ]; then workdir=/app; else workdir="$(pwd)"; fi; fi; '
                f'instruction="$(cat {IN_CONTAINER_INPUT}/instruction.txt)"; '
                f'{IN_CONTAINER_BINARY} --quiet --no-update --no-selfdev '
                '--provider-profile bench --model "$JCODE_MODEL" --tool-profile minimal '
                '-C "$workdir" run --ndjson "$instruction" '
                f'> {IN_CONTAINER_OUTPUT}/events.ndjson 2> {IN_CONTAINER_OUTPUT}/stderr.txt'
            ),
            env={
                "HOME": IN_CONTAINER_HOME,
                "JCODE_HOME": IN_CONTAINER_HOME,
                "JCODE_RUNTIME_DIR": IN_CONTAINER_RUNTIME,
                "JCODE_NO_TELEMETRY": "1",
                "JCODE_MODEL": self._model,
                "BENCH_API_KEY": API_KEY,
                "SSL_CERT_FILE": IN_CONTAINER_CA_BUNDLE,
                "OPENSSL_CERT_FILE": IN_CONTAINER_CA_BUNDLE,
            },
        )
        (self.logs_dir / "exec_stdout.txt").write_text(result.stdout or "")
        (self.logs_dir / "exec_stderr.txt").write_text(result.stderr or "")
        (self.logs_dir / "exec_return_code.txt").write_text(str(result.return_code))
        try:
            await environment.download_dir(IN_CONTAINER_OUTPUT, self.logs_dir / "jcode-output")
        except Exception as exc:  # noqa: BLE001
            (self.logs_dir / "download_error.txt").write_text(str(exc))

        payload = _load_final_payload(self.logs_dir / "jcode-output")
        metadata: dict[str, Any] = {
            "return_code": result.return_code,
            "provider": "bench",
            "model": self._model,
            "api_base": API_BASE,
        }
        if payload is not None:
            usage = payload.get("usage") or {}
            context.n_input_tokens = usage.get("input_tokens")
            context.n_output_tokens = usage.get("output_tokens")
            metadata["jcode_result"] = payload
        context.metadata = metadata
