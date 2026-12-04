import json
import logging
import os
import subprocess
import uuid
from types import SimpleNamespace

import pytest

from frognano.config import DockerConfig
from frognano.harness.leaf.environment import LeafEnvironment
from frognano.runtimes.docker import DockerTaskRuntime
from frognano.runtimes.errors import CommandTimeoutError, PodExecutionError


@pytest.fixture
def container(monkeypatch):
    calls = []
    networks = {"bridge": {}, "extra": {}}

    def docker(self, arguments, **kwargs):
        calls.append((arguments, kwargs))
        if arguments[0] == "inspect":
            return json.dumps(networks), 0
        if arguments[:2] == ["network", "disconnect"]:
            del networks[arguments[2]]
        return "", 0

    monkeypatch.setattr(DockerTaskRuntime, "_docker", docker)
    monkeypatch.setattr(
        DockerTaskRuntime,
        "_bootstrap_executor",
        lambda self: calls.append((["bootstrap"], {})),
    )
    monkeypatch.setattr(
        DockerTaskRuntime,
        "_initialize",
        lambda self: calls.append((["initialize"], {})),
    )
    task = {
        "instance_id": "task-a",
        "docker_image": "example/task@sha256:abc",
        "repo_path": "/testbed",
        "agent_timeout_sec": 60,
        "verifier_timeout_sec": 30,
        "agent_network_mode": "public",
        "verifier_network_mode": "no-network",
        "environment_env": {"MESSAGE": "a value with spaces"},
        "resources": {"memory": "1G", "cpu_limit": None},
    }
    return task, calls, networks


def test_container_lifecycle_preserves_image_environment_and_resources(container):
    task, calls, _ = container
    runtime = DockerTaskRuntime(task, DockerConfig(), run_id="run")
    [create] = [args for args, _ in calls if args[0] == "create"]
    assert create[create.index("--memory") + 1] == str(1024**3)
    assert "--cpus" not in create
    assert create[create.index("--env") + 1] == "MESSAGE=a value with spaces"
    assert create[create.index("--entrypoint") + 1] == "/bin/sh"
    assert create[create.index("--workdir") + 1] == "/"
    assert task["docker_image"] in create
    assert [args[0] for args, _ in calls] == [
        "version",
        "create",
        "start",
        "bootstrap",
        "initialize",
    ]

    runtime.close()
    assert calls[-1][0] == ["rm", "--force", "--volumes", runtime.pod_name]


def test_resource_overrides_and_start_timeout(container):
    task, calls, _ = container
    task["resources"].update(memory_limit="2Gi", cpu_limit="1.5")
    DockerTaskRuntime(
        task,
        DockerConfig(memory_limit="3Gi", start_timeout_sec=42),
        run_id="run",
    )
    [create] = [args for args, _ in calls if args[0] == "create"]
    assert create[create.index("--memory") + 1] == str(3 * 1024**3)
    assert create[create.index("--cpus") + 1] == "1.5"
    assert all(
        kwargs["timeout"] == 42
        for args, kwargs in calls
        if args[0] in {"create", "start"}
    )


@pytest.mark.parametrize("memory", ["0", "-1", "0.5"])
def test_invalid_memory_is_rejected_before_container_creation(container, memory):
    task, calls, _ = container
    with pytest.raises(ValueError, match="positive byte count"):
        DockerTaskRuntime(task, DockerConfig(memory_limit=memory), run_id="run")
    assert not any(args[0] == "create" for args, _ in calls)


def test_no_network_is_applied_after_setup_and_verified(container):
    task, calls, networks = container
    task["agent_network_mode"] = "no-network"
    runtime = DockerTaskRuntime(task, DockerConfig(), run_id="run")
    assert networks == {}
    steps = [args[0] for args, _ in calls]
    assert steps.index("initialize") < steps.index("network")
    assert [args for args, _ in calls if args[:2] == ["network", "disconnect"]] == [
        ["network", "disconnect", "bridge", runtime.pod_name],
        ["network", "disconnect", "extra", runtime.pod_name],
    ]
    runtime._enable_network_isolation()


def test_isolation_failure_removes_container(container, monkeypatch):
    task, calls, _ = container
    task["agent_network_mode"] = "no-network"
    monkeypatch.setattr(DockerTaskRuntime, "_networks", lambda self: {"bridge": {}})
    # Keep reporting an attached network even after a successful disconnect.
    with pytest.raises(PodExecutionError, match="still has network access"):
        DockerTaskRuntime(task, DockerConfig(), run_id="run")
    assert calls[-1][0][:2] == ["rm", "--force"]


def test_recreation_stops_old_container_even_when_keep_is_enabled(container):
    task, calls, networks = container
    runtime = DockerTaskRuntime(task, DockerConfig(keep_containers=True), run_id="run")
    old_name = runtime.pod_name
    calls.clear()
    runtime.recreate(verifier=True)
    assert runtime.pod_name != old_name
    assert runtime._verifier_mode
    assert networks == {}
    assert calls[0][0] == ["rm", "--force", "--volumes", old_name]
    assert calls[1][0][0] == "create"
    calls.clear()
    runtime.close()
    assert calls == []


def test_failed_initialization_removes_container(container, monkeypatch):
    task, calls, _ = container

    def initialize(self):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(DockerTaskRuntime, "_initialize", initialize)
    with pytest.raises(RuntimeError, match="setup failed"):
        DockerTaskRuntime(task, DockerConfig(), run_id="run")
    assert calls[-1][0][:2] == ["rm", "--force"]


@pytest.fixture
def transport():
    runtime = object.__new__(DockerTaskRuntime)
    runtime.docker_config = DockerConfig(executable="docker-test")
    runtime.pod_name = "test-container"
    runtime.logger = logging.getLogger(__name__)
    return runtime


@pytest.mark.parametrize("input_text", [None, "file contents\n"])
def test_exec_preserves_arguments_stdin_and_exit_status(
    transport, monkeypatch, input_text
):
    def run(arguments, **kwargs):
        if arguments[1] == "inspect":
            return SimpleNamespace(stdout="true\n", returncode=0)
        expected = ["docker-test", "exec"]
        if input_text is not None:
            expected.append("--interactive")
        assert arguments == expected + [
            "test-container",
            "/bin/bash",
            "-c",
            "printf 'a b'; exit 7",
        ]
        assert kwargs["input"] == input_text
        assert kwargs["timeout"] == 12
        assert kwargs["stderr"] == subprocess.STDOUT
        return SimpleNamespace(stdout="a b", returncode=7)

    monkeypatch.setattr("frognano.runtimes.docker.subprocess.run", run)
    assert transport._exec(
        ["/bin/bash", "-c", "printf 'a b'; exit 7"],
        timeout=12,
        operation="test",
        input_text=input_text,
    ) == ("a b", 7)


@pytest.mark.parametrize(
    "error,expected",
    [
        (OSError("missing executable"), PodExecutionError),
        (
            subprocess.TimeoutExpired("docker", 5, output=b"partial output"),
            CommandTimeoutError,
        ),
    ],
)
def test_cli_failures_are_explicit(transport, monkeypatch, error, expected):
    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr("frognano.runtimes.docker.subprocess.run", run)
    with pytest.raises(expected) as caught:
        transport._exec(["true"], timeout=5, operation="test")
    if isinstance(caught.value, CommandTimeoutError):
        assert caught.value.output == "partial output"


@pytest.mark.parametrize("code", [-9, 125])
def test_exec_transport_failure_is_recoverable(transport, monkeypatch, code):
    monkeypatch.setattr(
        "frognano.runtimes.docker.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout="engine failed", returncode=code
        ),
    )
    with pytest.raises(PodExecutionError, match="engine failed"):
        transport._exec(["true"], timeout=5, operation="test")


@pytest.mark.parametrize("state,status_code", [("false", 0), ("not found", 1)])
def test_stopped_or_missing_container_triggers_recovery(
    transport, monkeypatch, state, status_code
):
    def run(arguments, **kwargs):
        if arguments[1] == "inspect":
            return SimpleNamespace(stdout=state, returncode=status_code)
        return SimpleNamespace(stdout="container unavailable", returncode=1)

    monkeypatch.setattr("frognano.runtimes.docker.subprocess.run", run)
    with pytest.raises(PodExecutionError, match="lost container"):
        transport._exec(["true"], timeout=5, operation="copy")


def test_recreation_does_not_start_replay_before_successful_removal(
    transport, monkeypatch
):
    calls = []

    def run(arguments, **kwargs):
        calls.append(arguments)
        return SimpleNamespace(stdout="daemon unavailable", returncode=1)

    monkeypatch.setattr("frognano.runtimes.docker.subprocess.run", run)
    with pytest.raises(PodExecutionError, match="could not remove"):
        transport.recreate()
    assert calls == [["docker-test", "rm", "--force", "--volumes", "test-container"]]


def test_cleanup_handles_missing_containers_and_logs_other_failures(
    transport, monkeypatch, caplog
):
    for output in ("Error: No such container: test-container", "permission denied"):
        monkeypatch.setattr(
            "frognano.runtimes.docker.subprocess.run",
            lambda *args, **kwargs: SimpleNamespace(stdout=output, returncode=1),
        )
        transport.close()
    assert "permission denied" in caplog.text
    assert "No such container" not in caplog.text


def test_real_docker_file_protocol_tools_grading_and_recovery(tmp_path):
    image = os.environ.get("FROGNANO_DOCKER_TEST_IMAGE")
    if not image:
        pytest.skip(
            "set FROGNANO_DOCKER_TEST_IMAGE to a local Bash/coreutils/Python image"
        )
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test.sh").write_text(
        "test \"$(cat /tmp/task/example.txt)\" = 'hello' && "
        "printf '1\\n' > /logs/verifier/reward.txt\n"
    )
    task = {
        "instance_id": "docker-smoke",
        "docker_image": image,
        "repo_path": "/tmp",
        "instruction": "Write hello to example.txt.",
        "agent_timeout_sec": 60,
        "verifier_timeout_sec": 30,
        "agent_network_mode": "no-network",
        "verifier_network_mode": "no-network",
        "require_git_patch": False,
        "setup_commands": ["mkdir -p /tmp/task"],
        "tests_dir": str(tests),
    }
    runtime = DockerTaskRuntime(task, DockerConfig(), run_id=uuid.uuid4().hex)
    try:
        environment = LeafEnvironment(runtime)
        environment.execute(
            "Write", {"file_path": "/tmp/task/example.txt", "content": "hello"}
        )
        assert runtime.run("cat task/example.txt; printf '\\n'; exit 7") == (
            "hello\n",
            7,
        )
        assert environment.compute_reward()[0] == 1
        assert runtime._networks() == {}
        with pytest.raises(CommandTimeoutError):
            runtime.run("sleep 5", timeout=0.1)
        old_name = runtime.pod_name
        runtime._remove_container()
        environment.execute("Read", {"file_path": "/tmp/task/example.txt"})
        assert runtime.pod_name != old_name
        assert runtime.run("cat task/example.txt") == ("hello", 0)
        runtime.recreate()
        assert runtime.run("test ! -f task/example.txt") == ("", 0)
    finally:
        runtime.close()
