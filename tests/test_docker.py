import json
import os
import shutil
import subprocess
import uuid

import pytest

from frognano.config import DockerConfig
from frognano.harness.leaf.environment import LeafEnvironment
from frognano.runtimes.docker import DockerTaskRuntime
from frognano.runtimes.errors import CommandTimeoutError, PodExecutionError


def _task(**overrides):
    return {
        "instance_id": "local-test",
        "docker_image": "example:1",
        "repo_path": "/workspace",
        "instruction": "Solve the task",
        "agent_timeout_sec": 60,
        "verifier_timeout_sec": 60,
        **overrides,
    }


class FakeDocker:
    def __init__(self):
        self.calls = []
        self.events = []
        self.networks = {"bridge": {}, "extra": {}}
        self.running = True
        self.exec_output = b"stdout\r\nstderr\n"
        self.exec_code = 0
        self.failures = {}

    def run(self, command, **kwargs):
        arguments = command[1:]
        self.calls.append((command, kwargs))
        action = arguments[0]
        self.events.append(action)
        code = 0
        if action in self.failures:
            output, code = self.failures[action]
        elif action == "info":
            output = b"linux\n"
        elif action == "run":
            output = b"container-id\n"
        elif action == "exec":
            output, code = self.exec_output, self.exec_code
        elif action == "inspect":
            if arguments[2] == "{{json .State}}":
                output = json.dumps({"Running": self.running}).encode()
            else:
                output = json.dumps(self.networks).encode()
        elif action == "network":
            self.networks.pop(arguments[-2], None)
            output = b""
        else:
            assert action == "rm"
            output = b"removed\n"
        return subprocess.CompletedProcess(command, code, stdout=output)


@pytest.fixture
def docker_cli(monkeypatch):
    cli = FakeDocker()
    monkeypatch.setattr("frognano.runtimes.docker.subprocess.run", cli.run)
    monkeypatch.setattr(
        DockerTaskRuntime,
        "_bootstrap_executor",
        lambda self: cli.events.append("bootstrap"),
    )
    monkeypatch.setattr(
        DockerTaskRuntime, "_initialize", lambda self: cli.events.append("initialize")
    )
    return cli


def test_docker_launch_overrides_entrypoint_and_applies_resources(docker_cli) -> None:
    runtime = DockerTaskRuntime(
        _task(
            resources={"cpu": "1", "memory": "1G", "memory_limit": "4Gi"},
            environment_env={"SPECIAL": "space and 'quotes'"},
        ),
        DockerConfig(executable="docker-custom", memory_limit="2Gi"),
        run_id="run",
    )
    command, kwargs = docker_cli.calls[1]
    assert command[0] == "docker-custom"
    assert command[command.index("--name") + 1] == runtime.pod_name
    assert command[command.index("--memory") + 1] == str(2 * 1024**3)
    assert command[command.index("--cpus") + 1] == "1"
    assert command[command.index("--env") + 1] == "SPECIAL=space and 'quotes'"
    assert command[command.index("--entrypoint") + 1] == "/bin/sh"
    assert command[command.index("--workdir") + 1] == "/workspace"
    assert command[-3:] == [
        "example:1",
        "-c",
        "trap : TERM INT; while :; do sleep 300; done",
    ]
    assert kwargs["timeout"] == 900
    assert docker_cli.events == ["info", "run", "bootstrap", "initialize"]
    runtime.close()
    assert docker_cli.calls[-1][0][1:] == [
        "rm",
        "--force",
        "--volumes",
        runtime.pod_name,
    ]


def test_docker_honors_unlimited_cpu_and_task_memory(docker_cli) -> None:
    runtime = DockerTaskRuntime(
        _task(resources={"cpu_limit": None, "memory": "512M"}),
        DockerConfig(),
        run_id="run",
    )
    command = docker_cli.calls[1][0]
    assert "--cpus" not in command
    assert command[command.index("--memory") + 1] == str(512 * 1024**2)
    runtime.close()


@pytest.mark.parametrize(
    "resources",
    [{"memory": "0"}, {"memory": "-1G"}, {"cpu": "nan"}, {"cpu_limit": "-1"}],
)
def test_docker_rejects_invalid_resources_before_launch(docker_cli, resources) -> None:
    with pytest.raises(ValueError):
        DockerTaskRuntime(_task(resources=resources), DockerConfig(), run_id="run")
    assert "run" not in docker_cli.events


def test_no_network_disconnects_every_network_after_setup(docker_cli) -> None:
    runtime = DockerTaskRuntime(
        _task(agent_network_mode="no-network"), DockerConfig(), run_id="run"
    )
    assert docker_cli.networks == {}
    assert docker_cli.events == [
        "info",
        "run",
        "bootstrap",
        "initialize",
        "inspect",
        "network",
        "network",
        "inspect",
    ]
    runtime._enable_network_isolation()
    runtime.close()


def test_network_isolation_failure_cleans_up_and_does_not_run_agent(docker_cli) -> None:
    docker_cli.failures["network"] = (b"disconnect failed", 1)
    with pytest.raises(PodExecutionError, match="disconnect failed"):
        DockerTaskRuntime(
            _task(agent_network_mode="no-network"), DockerConfig(), run_id="run"
        )
    assert docker_cli.events[-1] == "rm"


def test_network_isolation_checks_disconnect_result(docker_cli, monkeypatch) -> None:
    monkeypatch.setattr(DockerTaskRuntime, "_networks", lambda self: {"bridge": {}})
    with pytest.raises(PodExecutionError, match="still has networks"):
        DockerTaskRuntime(
            _task(agent_network_mode="no-network"), DockerConfig(), run_id="run"
        )
    assert docker_cli.events[-1] == "rm"


def test_recreation_stops_old_container_even_when_kept(docker_cli) -> None:
    runtime = DockerTaskRuntime(
        _task(), DockerConfig(keep_containers=True), run_id="run"
    )
    previous = runtime.pod_name
    docker_cli.events.clear()

    runtime.recreate(verifier=True)

    assert runtime.pod_name != previous
    assert runtime._verifier_mode is True
    assert docker_cli.events == ["rm", "run", "bootstrap", "initialize"]
    count = len(docker_cli.calls)
    runtime.close()
    assert len(docker_cli.calls) == count


def test_failed_removal_prevents_replay(docker_cli) -> None:
    runtime = DockerTaskRuntime(_task(), DockerConfig(), run_id="run")
    previous = runtime.pod_name
    docker_cli.failures["rm"] = (b"daemon unavailable", 1)
    with pytest.raises(PodExecutionError, match="daemon unavailable"):
        runtime.recreate()
    assert runtime.pod_name == previous
    assert docker_cli.events.count("run") == 1


def test_start_failure_preserves_original_error_when_cleanup_fails(docker_cli, caplog):
    docker_cli.failures.update(
        run=(b"image pull failed", 125), rm=(b"daemon unavailable", 1)
    )
    with pytest.raises(PodExecutionError, match="image pull failed"):
        DockerTaskRuntime(_task(), DockerConfig(), run_id="run")
    assert "Failed to delete Docker container" in caplog.text


def test_docker_requires_linux_daemon(docker_cli) -> None:
    docker_cli.failures["info"] = (b"windows\n", 0)
    with pytest.raises(RuntimeError, match="Linux containers"):
        DockerTaskRuntime(_task(), DockerConfig(), run_id="run")
    assert docker_cli.events == ["info"]


@pytest.mark.parametrize("output", [b"not-json", b"[]", b'{"Running": "true"}'])
def test_exec_rejects_invalid_container_state(docker_cli, output) -> None:
    runtime = DockerTaskRuntime(_task(), DockerConfig(), run_id="run")
    docker_cli.exec_code = 1
    docker_cli.failures["inspect"] = (output, 0)
    with pytest.raises(PodExecutionError, match="Invalid Docker container state"):
        runtime._exec(["true"], timeout=1, operation="probe")
    runtime.close()


@pytest.mark.parametrize("output", [b"not-json", b"null"])
def test_network_isolation_rejects_invalid_inspection(docker_cli, output) -> None:
    docker_cli.failures["inspect"] = (output, 0)
    with pytest.raises(PodExecutionError, match="Invalid Docker container networks"):
        DockerTaskRuntime(
            _task(agent_network_mode="no-network"), DockerConfig(), run_id="run"
        )
    assert docker_cli.events[-1] == "rm"


def test_cleanup_tolerates_already_removed_container(docker_cli) -> None:
    runtime = DockerTaskRuntime(_task(), DockerConfig(), run_id="run")
    docker_cli.failures["rm"] = (b"Error: No such container: local-test", 1)
    runtime._remove_container()


@pytest.mark.parametrize("code", [0, 1, 126, 127])
def test_exec_preserves_bytes_stdin_and_command_exit_codes(docker_cli, code) -> None:
    runtime = DockerTaskRuntime(_task(), DockerConfig(), run_id="run")
    docker_cli.exec_code = code
    assert runtime._exec(
        ["bash", "-c", "command"],
        timeout=17,
        operation="probe",
        input_text="payload\n",
    ) == ("stdout\r\nstderr\n", code)
    command, kwargs = next(
        (command, kwargs)
        for command, kwargs in docker_cli.calls
        if command[1] == "exec"
    )
    assert command[1:] == [
        "exec",
        "--workdir",
        "/",
        "--interactive",
        runtime.pod_name,
        "bash",
        "-c",
        "command",
    ]
    assert kwargs["input"] == b"payload\n"
    assert kwargs["timeout"] == 17
    runtime.close()


@pytest.mark.parametrize("running,code", [(False, 1), (True, 125), (True, -15)])
def test_exec_maps_transport_failure_to_recoverable_error(docker_cli, running, code):
    runtime = DockerTaskRuntime(_task(), DockerConfig(), run_id="run")
    docker_cli.running = running
    docker_cli.exec_code = code
    with pytest.raises(PodExecutionError, match="probe in Docker container"):
        runtime._exec(["true"], timeout=1, operation="probe")
    runtime.close()


@pytest.mark.parametrize("failure", ["timeout", "missing"])
def test_docker_cli_reports_timeout_output_and_missing_executable(
    docker_cli, monkeypatch, failure
) -> None:
    runtime = DockerTaskRuntime(_task(), DockerConfig(), run_id="run")

    def fail(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args[0], 1, output=b"partial\r\n")
        raise FileNotFoundError("docker missing")

    monkeypatch.setattr("frognano.runtimes.docker.subprocess.run", fail)
    if failure == "timeout":
        with pytest.raises(CommandTimeoutError) as error:
            runtime._exec(["true"], timeout=1, operation="probe")
        assert error.value.output == "partial\r\n"
    else:
        with pytest.raises(PodExecutionError, match="docker missing"):
            runtime._exec(["true"], timeout=1, operation="probe")


@pytest.fixture
def real_docker_image():
    if not shutil.which("docker"):
        pytest.skip("Docker CLI unavailable")
    image = os.environ.get("FROGNANO_TEST_DOCKER_IMAGE", "python:3.12-slim")
    try:
        daemon = subprocess.run(
            ["docker", "info", "--format", "{{.OSType}}"],
            capture_output=True,
            timeout=10,
        )
        available = subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"Docker unavailable: {exc}")
    if daemon.returncode != 0 or daemon.stdout.strip() != b"linux":
        pytest.skip("Linux Docker daemon unavailable")
    if available.returncode != 0:
        pytest.skip(f"Pull {image} to run Docker integration tests")
    return image


@pytest.fixture
def real_runtime(real_docker_image, tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test.sh").write_text(
        'test "$(cat /workspace/result.txt)" = solved && '
        "printf 1 > /logs/verifier/reward.txt\n",
        encoding="utf-8",
    )
    runtime = DockerTaskRuntime(
        _task(
            docker_image=real_docker_image,
            require_git_patch=False,
            setup_commands=["mkdir -p /workspace"],
            tests_dir=str(tests),
            agent_network_mode="no-network",
            verifier_network_mode="no-network",
        ),
        DockerConfig(memory_limit="512Mi"),
        run_id=uuid.uuid4().hex[:12],
    )
    try:
        yield runtime
    finally:
        runtime.close()


def test_real_docker_leaf_tools_grading_and_network_isolation(real_runtime) -> None:
    runtime = real_runtime
    assert runtime._networks() == {}
    environment = LeafEnvironment(runtime)
    environment.execute(
        "Write", {"file_path": "/workspace/result.txt", "content": "solved"}
    )
    assert "solved" in environment.execute(
        "Read", {"file_path": "/workspace/result.txt"}
    )
    assert runtime.run(
        'python3 -c "import errno, socket; '
        "s = socket.socket(); s.settimeout(1); "
        "assert s.connect_ex(('192.0.2.1', 443)) == errno.ENETUNREACH\""
    ) == ("", 0)
    assert environment.compute_reward()[0] == 1.0
    assert environment.patch() == ""


def test_real_docker_timeouts_and_recovery_stop_old_execution(real_runtime) -> None:
    runtime = real_runtime
    environment = LeafEnvironment(runtime)
    environment.execute(
        "Write", {"file_path": "/workspace/result.txt", "content": "solved"}
    )
    with pytest.raises(CommandTimeoutError) as error:
        runtime.run("printf 'before sleep'; sleep 10", timeout=0.1)
    assert error.value.output == "before sleep"
    previous = runtime.pod_name
    subprocess.run(["docker", "kill", previous], check=True, capture_output=True)

    assert "solved" in environment.execute(
        "Read", {"file_path": "/workspace/result.txt"}
    )
    assert runtime.pod_name != previous
    assert runtime._networks() == {}
    assert (
        subprocess.run(["docker", "inspect", previous], capture_output=True).returncode
        != 0
    )
