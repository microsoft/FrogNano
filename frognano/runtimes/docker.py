"""Local container transport for the shared task execution and grading logic."""

from __future__ import annotations

import json
import logging
import subprocess
from typing import Any

from kubernetes.utils.quantity import parse_quantity

from frognano.config import DockerConfig, KubernetesConfig
from frognano.runtimes.errors import CommandTimeoutError, PodExecutionError
from frognano.runtimes.kubernetes import KubernetesTaskRuntime, _pod_name, _quantity


class DockerTaskRuntime(KubernetesTaskRuntime):
    def __init__(
        self,
        task: dict[str, Any],
        config: DockerConfig,
        *,
        run_id: str,
        logger: logging.Logger | None = None,
    ) -> None:
        self.docker_config = config
        # Reuse task setup, file-backed execution, patch capture and grading;
        # only container lifecycle, transport and isolation differ.
        super().__init__(
            task,
            KubernetesConfig(namespace="docker"),
            run_id=run_id,
            logger=logger,
        )

    def _docker(
        self,
        arguments: list[str],
        *,
        timeout: float = 30,
        input_text: str | None = None,
        check: bool = True,
    ) -> tuple[str, int]:
        try:
            result = subprocess.run(
                [self.docker_config.executable, *arguments],
                input=input_text,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = (exc.output or b"").decode("utf-8", errors="replace")
            raise CommandTimeoutError(
                f"container CLI {arguments[0]} timed out after {timeout:g}s",
                output=output,
            ) from exc
        except OSError as exc:
            raise PodExecutionError(
                f"could not run {self.docker_config.executable!r}: {exc}"
            ) from exc
        if check and result.returncode != 0:
            raise PodExecutionError(
                f"container CLI {arguments[0]} failed ({result.returncode}): "
                f"{result.stdout[-2000:]}"
            )
        return result.stdout, result.returncode

    def _load_clients(self) -> None:
        self._docker(["version", "--format", "{{.Server.Version}}"])

    def _create_pod(self) -> None:
        resources = self.task.get("resources") or {}
        arguments = [
            "create",
            "--name",
            self.pod_name,
            "--label",
            "app.kubernetes.io/name=frognano-eval",
            "--workdir",
            "/",
            "--entrypoint",
            "/bin/sh",
        ]
        memory = (
            self.docker_config.memory_limit
            or resources.get("memory_limit")
            or resources.get("memory")
            or "8G"
        )
        memory_bytes = parse_quantity(_quantity(str(memory)))
        if memory_bytes <= 0 or memory_bytes != int(memory_bytes):
            raise ValueError("container memory limit must be a positive byte count")
        arguments += ["--memory", str(int(memory_bytes))]
        cpu_limit = resources.get("cpu_limit", resources.get("cpu") or "0.5")
        if cpu_limit is not None:
            arguments += ["--cpus", str(cpu_limit)]
        for key, value in dict(self.task.get("environment_env") or {}).items():
            arguments += ["--env", f"{key}={value}"]
        arguments += [
            str(self.task["docker_image"]),
            "-c",
            "trap : TERM INT; while :; do sleep 300; done",
        ]
        self.logger.info("Creating container %s", self.pod_name)
        self._docker(arguments, timeout=self.docker_config.start_timeout_sec)
        self._docker(
            ["start", self.pod_name], timeout=self.docker_config.start_timeout_sec
        )
        self._bootstrap_executor()
        self._initialize()
        mode = "verifier_network_mode" if self._verifier_mode else "agent_network_mode"
        if self.task.get(mode) == "no-network":
            self._enable_network_isolation()

    def _exec(
        self,
        command: list[str],
        *,
        timeout: float,
        operation: str,
        input_text: str | None = None,
    ) -> tuple[str, int]:
        if timeout <= 0:
            raise ValueError("command timeout must be positive")
        arguments = ["exec"]
        if input_text is not None:
            arguments.append("--interactive")
        arguments += [self.pod_name, *command]
        output, code = self._docker(
            arguments, timeout=timeout, input_text=input_text, check=False
        )
        if code < 0 or code == 125:
            raise PodExecutionError(
                f"{operation} in container {self.pod_name} failed ({code}): "
                f"{output[-2000:]}"
            )
        if code != 0:
            state, status_code = self._docker(
                ["inspect", "--format", "{{.State.Running}}", self.pod_name],
                check=False,
            )
            if status_code != 0 or state.strip() != "true":
                raise PodExecutionError(
                    f"{operation} lost container {self.pod_name}: "
                    f"{output[-2000:]}; {state[-2000:]}"
                )
        return output, code

    def _pod_status_detail(self) -> str:
        try:
            output, _ = self._docker(
                ["inspect", "--format", "{{json .State}}", self.pod_name]
            )
        except (PodExecutionError, CommandTimeoutError) as exc:
            self.logger.warning(
                "Could not inspect container %s: %s", self.pod_name, exc
            )
            return f"container status unavailable: {exc}"
        return output.strip()

    def _networks(self) -> dict[str, Any]:
        output, _ = self._docker(
            ["inspect", "--format", "{{json .NetworkSettings.Networks}}", self.pod_name]
        )
        networks = json.loads(output)
        if not isinstance(networks, dict):
            raise PodExecutionError("container returned invalid network information")
        return networks

    def _enable_network_isolation(self) -> None:
        for network in self._networks():
            if network != "none":
                self._docker(["network", "disconnect", network, self.pod_name])
        if any(network != "none" for network in self._networks()):
            raise PodExecutionError(
                f"container {self.pod_name} still has network access after isolation"
            )

    def _remove_container(self) -> None:
        output, code = self._docker(
            ["rm", "--force", "--volumes", self.pod_name], check=False
        )
        missing = any(
            marker in output.lower()
            for marker in ("no such container", "no container with name or id")
        )
        if code != 0 and not missing:
            raise PodExecutionError(
                f"could not remove container {self.pod_name} ({code}): "
                f"{output[-2000:]}"
            )

    def recreate(self, *, verifier: bool = False) -> None:
        self._remove_container()
        self._recovery_count += 1
        self.pod_name = _pod_name(
            self._pod_prefix,
            str(self.task["instance_id"]),
            f"{self._run_id}-recovery-{self._recovery_count}",
        )
        self._verifier_mode = verifier
        self._create_pod()

    def close(self) -> None:
        if self.docker_config.keep_containers:
            self.logger.info("Keeping container %s", self.pod_name)
            return
        try:
            self._remove_container()
        except (PodExecutionError, CommandTimeoutError) as exc:
            self.logger.warning("Failed to remove container %s: %s", self.pod_name, exc)
