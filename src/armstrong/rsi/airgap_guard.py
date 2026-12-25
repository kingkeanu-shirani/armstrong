"""
Project Armstrong — v0.7.0 Air-Gapped Execution Guard (Zero-External-Teacher Firewall).

Enforces strict in-process and subprocess network air-gapping during pure endogenous
recursive self-improvement ("Armstrong Edits Armstrong") so no external LLM API,
remote host, or network CLI binary can ever be contacted during proposal or audit:

  1. Monkeypatches ``socket.socket``, ``socket.create_connection``, ``socket.getaddrinfo``,
     ``urllib.request.urlopen``, ``http.client.HTTPConnection.connect``, and
     ``http.client.HTTPSConnection.connect`` to raise ``AirGapViolationError`` immediately.
  2. Scrubs external API keys from ``os.environ`` and enforces offline flags
     (``HF_HUB_OFFLINE="1"``, ``TRANSFORMERS_OFFLINE="1"``, ``NO_PROXY="*"``,
     ``ARMSTRONG_AIRGAP_ACTIVE="1"``).
  3. Restores 100% of original network callables and original ``os.environ`` entries
     cleanly in ``__exit__`` (including on exceptions and across nested re-entrant guards).
  4. Provides ``build_airgapped_subprocess_env()`` and ``assert_safe_airgap_command()``
     rejecting network binaries (``curl``, ``wget``, ``ssh``, ``scp``, ``rsync``, ``gh``,
     ``nc``, ``ncat``, ``telnet``, ``ftp``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import os
from pathlib import Path
import re
import shlex
import socket
import threading
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union
import urllib.request


class AirGapViolationError(PermissionError):
    """Raised whenever code attempts outbound network access or a forbidden network CLI."""


SCRUBBED_API_ENV_KEYS: Tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "RUNPOD_API_KEY",
    "WANDB_API_KEY",
    "COHERE_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
)

AIRGAP_FORCED_ENV: Dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "NO_PROXY": "*",
    "ARMSTRONG_AIRGAP_ACTIVE": "1",
}

FORBIDDEN_NETWORK_BINARIES: FrozenSet[str] = frozenset(
    {
        "curl",
        "wget",
        "ssh",
        "scp",
        "rsync",
        "gh",
        "nc",
        "ncat",
        "telnet",
        "ftp",
    }
)

_SHELL_WRAPPERS: FrozenSet[str] = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
_PREFIX_WRAPPERS: FrozenSet[str] = frozenset(
    {"env", "sudo", "nohup", "time", "timeout", "nice", "command", "exec", "xargs"}
)
_PREFIX_VALUE_FLAGS: Dict[str, FrozenSet[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}),
    "sudo": frozenset({"-u", "-g", "-C", "-p", "-r", "-t", "-U", "-h"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "xargs": frozenset({"-I", "-L", "-n", "-P", "-d", "-E", "-s", "-a"}),
}
_SHELL_SPLIT_RE = re.compile(r"[|;&`]+|\$\(|\)")
_SHELL_C_FLAG_RE = re.compile(r"^-[A-Za-z]*c$")
_CMD_SUBST_RE = re.compile(r"\$\(([^()]+)\)|`([^`]+)`")

_MISSING = object()
_GUARD_LOCK = threading.RLock()
_ACTIVE_GUARD_STACK: List["AirGappedExecutionGuard"] = []
_SAVED_NETWORK_ORIGINALS: Optional[Dict[str, Any]] = None


@dataclass
class AirGapReport:
    """Telemetry summary for an ``AirGappedExecutionGuard`` execution window."""

    active: bool
    blocked_attempts: int = 0
    blocked_targets: List[str] = field(default_factory=list)
    scrubbed_env_keys: List[str] = field(default_factory=list)
    restored_cleanly: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active": bool(self.active),
            "blocked_attempts": int(self.blocked_attempts),
            "blocked_targets": list(self.blocked_targets),
            "scrubbed_env_keys": list(self.scrubbed_env_keys),
            "restored_cleanly": bool(self.restored_cleanly),
        }


def _record_and_raise(target_desc: str) -> None:
    with _GUARD_LOCK:
        seen_ids: set[int] = set()
        for guard in _ACTIVE_GUARD_STACK:
            gid = id(guard)
            if gid in seen_ids:
                continue
            seen_ids.add(gid)
            guard.blocked_attempts += 1
            guard.blocked_targets.append(target_desc)
    raise AirGapViolationError(
        f"AirGappedExecutionGuard blocked outbound network attempt: {target_desc}"
    )


def _blocked_socket_cls(*args: Any, **kwargs: Any) -> Any:
    _record_and_raise(f"socket.socket(args={args!r}, kwargs={kwargs!r})")


def _blocked_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
    _record_and_raise(f"socket.create_connection({address!r})")


def _blocked_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
    _record_and_raise(f"socket.getaddrinfo({host!r}, {port!r})")


def _blocked_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
    target = getattr(url, "full_url", url)
    _record_and_raise(f"urllib.request.urlopen({target!r})")


def _blocked_http_connect(self: Any) -> Any:
    host = getattr(self, "host", "unknown")
    port = getattr(self, "port", 80)
    _record_and_raise(f"http.client.HTTPConnection.connect({host!r}:{port!r})")


def _blocked_https_connect(self: Any) -> Any:
    host = getattr(self, "host", "unknown")
    port = getattr(self, "port", 443)
    _record_and_raise(f"http.client.HTTPSConnection.connect({host!r}:{port!r})")


def _install_network_patches_locked() -> None:
    global _SAVED_NETWORK_ORIGINALS
    if _SAVED_NETWORK_ORIGINALS is not None:
        return
    _SAVED_NETWORK_ORIGINALS = {
        "socket.socket": socket.socket,
        "socket.create_connection": socket.create_connection,
        "socket.getaddrinfo": socket.getaddrinfo,
        "urllib.request.urlopen": urllib.request.urlopen,
        "http.client.HTTPConnection.connect": http.client.HTTPConnection.connect,
        "http.client.HTTPSConnection.connect": http.client.HTTPSConnection.connect,
    }
    socket.socket = _blocked_socket_cls  # type: ignore[assignment,misc]
    socket.create_connection = _blocked_create_connection  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_getaddrinfo  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_urlopen  # type: ignore[assignment]
    http.client.HTTPConnection.connect = _blocked_http_connect  # type: ignore[method-assign]
    http.client.HTTPSConnection.connect = _blocked_https_connect  # type: ignore[method-assign]


def _restore_network_patches_locked() -> bool:
    global _SAVED_NETWORK_ORIGINALS
    if _SAVED_NETWORK_ORIGINALS is None:
        return True
    orig = _SAVED_NETWORK_ORIGINALS
    socket.socket = orig["socket.socket"]
    socket.create_connection = orig["socket.create_connection"]
    socket.getaddrinfo = orig["socket.getaddrinfo"]
    urllib.request.urlopen = orig["urllib.request.urlopen"]
    http.client.HTTPConnection.connect = orig["http.client.HTTPConnection.connect"]  # type: ignore[method-assign]
    http.client.HTTPSConnection.connect = orig["http.client.HTTPSConnection.connect"]  # type: ignore[method-assign]
    _SAVED_NETWORK_ORIGINALS = None

    return (
        socket.socket is orig["socket.socket"]
        and socket.create_connection is orig["socket.create_connection"]
        and socket.getaddrinfo is orig["socket.getaddrinfo"]
        and urllib.request.urlopen is orig["urllib.request.urlopen"]
        and http.client.HTTPConnection.connect is orig["http.client.HTTPConnection.connect"]
        and http.client.HTTPSConnection.connect is orig["http.client.HTTPSConnection.connect"]
    )


class AirGappedExecutionGuard:
    """
    Re-entrant, thread-safe air-gap execution context manager.

    Blocks outbound sockets, DNS resolution, ``urllib.request.urlopen``, and
    ``http.client.HTTP(S)Connection.connect``, scrubs external API credentials from
    ``os.environ``, enforces offline env flags, and guarantees exact teardown restoration
    even when exceptions occur or guards are nested.
    """

    def __init__(
        self,
        *,
        extra_scrub_keys: Sequence[str] = (),
        forced_env: Optional[Mapping[str, str]] = None,
    ) -> None:
        keys = list(SCRUBBED_API_ENV_KEYS)
        for k in extra_scrub_keys:
            ks = str(k).strip()
            if ks and ks not in keys:
                keys.append(ks)
        self._scrub_keys: Tuple[str, ...] = tuple(keys)
        self._forced_env: Dict[str, str] = dict(AIRGAP_FORCED_ENV)
        if forced_env is not None:
            for k, v in forced_env.items():
                self._forced_env[str(k)] = str(v)

        self.active: bool = False
        self.blocked_attempts: int = 0
        self.blocked_targets: List[str] = []
        self.scrubbed_env_keys: List[str] = []
        self.restored_cleanly: bool = False
        self._env_frames: List[Dict[str, Any]] = []

    def __enter__(self) -> "AirGappedExecutionGuard":
        with _GUARD_LOCK:
            if not _ACTIVE_GUARD_STACK:
                _install_network_patches_locked()
            _ACTIVE_GUARD_STACK.append(self)

            saved_env: Dict[str, Any] = {}
            tracked_keys = list(self._scrub_keys) + [
                k for k in self._forced_env if k not in self._scrub_keys
            ]
            for key in tracked_keys:
                saved_env[key] = os.environ[key] if key in os.environ else _MISSING

            for key in self._scrub_keys:
                if key in os.environ:
                    del os.environ[key]
                    if key not in self.scrubbed_env_keys:
                        self.scrubbed_env_keys.append(key)

            for key, val in self._forced_env.items():
                os.environ[key] = val

            self._env_frames.append(saved_env)
            self.active = True
            self.restored_cleanly = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        with _GUARD_LOCK:
            # Restore this frame's exact environment snapshot
            env_ok = True
            if self._env_frames:
                saved_env = self._env_frames.pop()
                for key, prev_val in saved_env.items():
                    if prev_val is _MISSING:
                        os.environ.pop(key, None)
                        if key in os.environ:
                            env_ok = False
                    else:
                        os.environ[key] = prev_val
                        if os.environ.get(key) != prev_val:
                            env_ok = False

            # Pop the most recent stack entry for this guard
            for idx in range(len(_ACTIVE_GUARD_STACK) - 1, -1, -1):
                if _ACTIVE_GUARD_STACK[idx] is self:
                    _ACTIVE_GUARD_STACK.pop(idx)
                    break

            net_ok = True
            if not _ACTIVE_GUARD_STACK:
                net_ok = _restore_network_patches_locked()

            if not self._env_frames:
                self.active = False
            self.restored_cleanly = bool(env_ok and net_ok)
        # Never swallow exceptions raised inside the guarded block
        return False

    def report(self) -> AirGapReport:
        return AirGapReport(
            active=self.active,
            blocked_attempts=self.blocked_attempts,
            blocked_targets=list(self.blocked_targets),
            scrubbed_env_keys=list(self.scrubbed_env_keys),
            restored_cleanly=self.restored_cleanly,
        )


def is_airgap_active() -> bool:
    """Returns ``True`` iff at least one ``AirGappedExecutionGuard`` is active."""
    with _GUARD_LOCK:
        return len(_ACTIVE_GUARD_STACK) > 0


def build_airgapped_subprocess_env(
    base_env: Optional[Mapping[str, str]] = None,
    *,
    extra_scrub_keys: Sequence[str] = (),
) -> Dict[str, str]:
    """
    Constructs a sanitized environment dict for offline local subprocess execution:
    removes all external API keys and injects ``HF_HUB_OFFLINE=1``,
    ``TRANSFORMERS_OFFLINE=1``, ``NO_PROXY=*``, and ``ARMSTRONG_AIRGAP_ACTIVE=1``.
    """
    env = dict(os.environ if base_env is None else base_env)
    for key in SCRUBBED_API_ENV_KEYS:
        env.pop(key, None)
    for key in extra_scrub_keys:
        env.pop(str(key), None)
    for key, val in AIRGAP_FORCED_ENV.items():
        env[key] = val
    return env


def _normalize_binary_name(token: str) -> str:
    cleaned = token.strip().strip("'\"")
    if not cleaned:
        return ""
    return Path(cleaned).name.lower()


def _check_tokens_for_network_binaries(tokens: Sequence[str], original_cmd: str) -> None:
    """Inspects parsed tokens, including env/sudo/shell-wrapper invocations."""
    idx = 0
    n = len(tokens)
    expect_cmd = True
    while idx < n:
        tok = tokens[idx]
        if tok in {"|", "||", "&&", ";"}:
            expect_cmd = True
            idx += 1
            continue

        # Handle embedded shell operators inside unsplit tokens
        if any(op in tok for op in ("|", ";", "&&", "||", "$(", "`")):
            for segment in _SHELL_SPLIT_RE.split(tok):
                seg = segment.strip()
                if seg:
                    try:
                        sub_tokens = shlex.split(seg)
                    except ValueError:
                        sub_tokens = seg.split()
                    if sub_tokens:
                        _check_tokens_for_network_binaries(sub_tokens, original_cmd)

        bin_name = _normalize_binary_name(tok)
        if expect_cmd:
            # Skip VAR=VALUE assignments preceding commands
            if "=" in tok and not tok.startswith("-") and "/" not in tok.split("=", 1)[0]:
                idx += 1
                continue
            if bin_name in FORBIDDEN_NETWORK_BINARIES:
                raise AirGapViolationError(
                    f"Air-gap command firewall rejected forbidden network binary `{bin_name}` "
                    f"in command: {original_cmd!r}"
                )
            if bin_name in _PREFIX_WRAPPERS:
                value_flags = _PREFIX_VALUE_FLAGS.get(bin_name, frozenset())
                idx += 1
                # Skip options (including option-argument pairs like `env -u VAR`, `sudo -u root`, `nice -n 10`)
                while idx < n:
                    cur = tokens[idx]
                    if cur == "--":
                        idx += 1
                        break
                    if cur in value_flags:
                        idx += 2
                        continue
                    if cur.startswith("-") or "=" in cur:
                        idx += 1
                        continue
                    break
                if bin_name == "timeout" and idx < n and re.match(r"^\d+(?:\.\d+)?[smhd]?$", tokens[idx]):
                    idx += 1
                expect_cmd = True
                continue
            if bin_name in _SHELL_WRAPPERS:
                # Inspect `-c` / `-lc` / `-euc` / `-ic` shell script payloads recursively
                j = idx + 1
                while j < n:
                    arg = tokens[j]
                    if _SHELL_C_FLAG_RE.match(arg) and (j + 1) < n:
                        script_payload = tokens[j + 1]
                        _inspect_shell_string(script_payload, original_cmd)
                        j += 2
                        continue
                    j += 1
                expect_cmd = False
            else:
                expect_cmd = False
        else:
            # Even in argument position, reject direct binary paths like `/usr/bin/curl`
            if "/" in tok and bin_name in FORBIDDEN_NETWORK_BINARIES:
                raise AirGapViolationError(
                    f"Air-gap command firewall rejected forbidden network binary path `{tok}` "
                    f"in command: {original_cmd!r}"
                )
        idx += 1


def _split_shell_tokens(segment: str) -> List[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _inspect_shell_string(cmd_str: str, original_cmd: str) -> None:
    """Recursively inspects command substitutions `$(...)` / backticks and compound shell segments."""
    for match in _CMD_SUBST_RE.finditer(cmd_str):
        inner = (match.group(1) or match.group(2) or "").strip()
        if inner:
            _inspect_shell_string(inner, original_cmd)
    for segment in _SHELL_SPLIT_RE.split(cmd_str):
        seg = segment.strip()
        if not seg:
            continue
        sub_tokens = _split_shell_tokens(seg)
        if sub_tokens:
            _check_tokens_for_network_binaries(sub_tokens, original_cmd)


def assert_safe_airgap_command(cmd: Union[str, Sequence[str]]) -> List[str]:
    """
    Validates a local command before subprocess execution, raising ``AirGapViolationError``
    if it invokes any forbidden network binary (``curl``, ``wget``, ``ssh``, ``scp``,
    ``rsync``, ``gh``, ``nc``, ``ncat``, ``telnet``, ``ftp``), including via ``bash -c``
    or ``env`` / ``sudo`` / ``nice`` / ``timeout`` / ``xargs`` wrappers or ``$(...)`` subshells.

    Returns the parsed argv list when safe.
    """
    if isinstance(cmd, str):
        stripped = cmd.strip()
        if not stripped:
            raise ValueError("Command string must be non-empty.")
        original_cmd = stripped
        tokens = _split_shell_tokens(stripped)
        _inspect_shell_string(stripped, original_cmd)
    else:
        tokens = [str(part) for part in cmd]
        if not tokens or not tokens[0].strip():
            raise ValueError("Command sequence must be non-empty.")
        original_cmd = " ".join(tokens)
        _inspect_shell_string(original_cmd, original_cmd)

    _check_tokens_for_network_binaries(tokens, original_cmd)
    return tokens


__all__ = [
    "AIRGAP_FORCED_ENV",
    "AirGapReport",
    "AirGapViolationError",
    "AirGappedExecutionGuard",
    "FORBIDDEN_NETWORK_BINARIES",
    "SCRUBBED_API_ENV_KEYS",
    "assert_safe_airgap_command",
    "build_airgapped_subprocess_env",
    "is_airgap_active",
]
