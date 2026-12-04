"""Local Docker CLI transport for the shared task execution and grading logic."""

from __future__ import annotations

import json
import logging
import math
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
        # Map lifecycle settings for inherited initialization and task logic;
        # no Kubernetes clients or cluster configuration are loaded.
        super().__init__(
            task,
            KubernetesConfig(keep_pods=config.keep_containers),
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
                input=input_text.encode("utf-8") if input_text is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or b"").decode("utf-8", errors="replace")
            raise CommandTimeoutError(
                f"Docker {arguments[0]} timed out after {timeout:g}s"
                f"\nOutput:\n{output[-2000:]}",
                output=output,
            ) from exc
        except OSError as exc:
            raise PodExecutionError(
                f"Cannot run Docker executable "
                f"{self.docker_config.executable!r}: {exc}"
            ) from exc
        output = result.stdout.decode("utf-8", errors="replace")
        if check and result.returncode != 0:
            raise PodExecutionError(
                f"Docker {arguments[0]} failed ({result.returncode}): "
                f"{output[-2000:]}"
            )
        return output, result.returncode

    def _load_clients(self) -> None:
        output, _ = self._docker(["info", "--format", "{{.OSType}}"])
        if output.strip() != "linux":
            raise RuntimeError("Docker must be configured to run Linux containers")

    def _create_pod(self) -> None:
        resources = self.task.get("resources") or {}
        memory = (
            self.docker_config.memory_limit
            or resources.get("memory_limit")
            or resources.get("memory")
            or "8G"
        )
        memory_bytes = int(parse_quantity(_quantity(str(memory))))
        if memory_bytes <= 0:
            raise ValueError("Docker memory limit must be positive")
        arguments = [
            "run",
            "--detach",
            "--name",
            self.pod_name,
            "--label",
            "app.kubernetes.io/name=frognano-eval",
            "--workdir",
            str(self.task["repo_path"]),
            "--memory",
            str(memory_bytes),
            "--entrypoint",
            "/bin/sh",
        ]
        cpu = resources.get("cpu_limit", resources.get("cpu", "0.5"))
        if cpu is not None:
            if not math.isfinite(float(cpu)) or float(cpu) <= 0:
                raise ValueError("Docker CPU limit must be positive and finite")
            arguments += ["--cpus", str(cpu)]
        for key, value in dict(self.task.get("environment_env") or {}).items():
            arguments += ["--env", f"{key}={value}"]
        arguments += [
            "--",
            str(self.task["docker_image"]),
            "-c",
            "trap : TERM INT; while :; do sleep 300; done",
        ]
        self.logger.info("Creating Docker container %s", self.pod_name)
        self._docker(arguments, timeout=self.docker_config.start_timeout_sec)
        self._bootstrap_executor()
        self._initialize()
        if self.task.get("agent_network_mode") == "no-network":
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
        arguments = ["exec", "--workdir", "/"]
        if input_text is not None:
            arguments.append("--interactive")
        output, code = self._docker(
            [*arguments, self.pod_name, *command],
            timeout=timeout,
            input_text=input_text,
            check=False,
        )
        if code != 0:
            state = self._inspect_state()
            if not state.get("Running") or code < 0 or code == 125:
                raise PodExecutionError(
                    f"{operation} in Docker container {self.pod_name} failed "
                    f"({code}): {output[-2000:]}; state={state}"
                )
        return output, code

    def _inspect_state(self) -> dict[str, Any]:
        output, _ = self._docker(
            ["inspect", "--format", "{{json .State}}", self.pod_name]
        )
        try:
            state = json.loads(output)
        except ValueError as exc:
            raise PodExecutionError(
                f"Invalid Docker container state: {output[-2000:]}"
            ) from exc
        if not isinstance(state, dict) or type(state.get("Running")) is not bool:
            raise PodExecutionError(f"Invalid Docker container state: {output[-2000:]}")
        return state

    def _pod_status_detail(self) -> str:
        try:
            return f"Docker container {self.pod_name}: {self._inspect_state()}"
        except (PodExecutionError, CommandTimeoutError, ValueError) as exc:
            self.logger.warning("Could not inspect Docker container: %s", exc)
            return f"Docker container status unavailable: {exc}"

    def _networks(self) -> dict[str, Any]:
        output, _ = self._docker(
            ["inspect", "--format", "{{json .NetworkSettings.Networks}}", self.pod_name]
        )
        try:
            networks = json.loads(output)
        except ValueError as exc:
            raise PodExecutionError(
                f"Invalid Docker container networks: {output[-2000:]}"
            ) from exc
        if not isinstance(networks, dict):
            raise PodExecutionError(f"Invalid Docker container networks: {output!r}")
        return networks

    def _enable_network_isolation(self) -> None:
        for network in self._networks():
            if network == "none":
                continue
            self._docker(["network", "disconnect", "--force", network, self.pod_name])
        remaining = set(self._networks()) - {"none"}
        if remaining:
            raise PodExecutionError(
                f"Docker container {self.pod_name} still has networks: "
                f"{sorted(remaining)}"
            )

    def _remove_container(self) -> None:
        output, code = self._docker(
            ["rm", "--force", "--volumes", self.pod_name], check=False
        )
        if code != 0 and "No such container:" not in output:
            raise PodExecutionError(
                f"Could not remove Docker container {self.pod_name}: {output[-2000:]}"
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
            self.logger.info("Keeping Docker container %s", self.pod_name)
            return
        try:
            self._remove_container()
        except (PodExecutionError, CommandTimeoutError) as exc:
            self.logger.warning("Failed to delete Docker container: %s", exc)
