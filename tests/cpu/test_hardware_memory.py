#!/usr/bin/env python
"""The memory a step may plan on: ``MemAvailable`` capped by the tightest headroom of the process's cgroup and its
ancestors, in v2 and v1 layouts, with inactive file pages counted free; ``None`` where neither reads."""

import pytest

from halo import hardware

_GIB = 1 << 30

# A private cgroup namespace: the process's cgroup is the mount's root.
_V2_PRIVATE = "0::/\n"

# A host cgroup namespace: the mount shows the whole hierarchy, the container's cgroup deep inside it.
_V2_HOST = "0::/system.slice/docker-c0.scope\n"

# cgroup v1 Docker: each controller's mount is the container's own cgroup, which /proc/self/cgroup names by host path.
_V1_DOCKER = "12:memory:/docker/c0\n4:cpu,cpuacct:/docker/c0\n1:name=systemd:/docker/c0\n"

# The limit v1 reports for an unlimited cgroup.
_V1_UNLIMITED = "9223372036854771712\n"


def _cgroups(monkeypatch, root, files: dict[str, str], membership: str) -> None:
    mount = root / "sys-fs-cgroup"
    for relative_path, content in files.items():
        path = mount / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (root / "proc-self-cgroup").write_text(membership)
    monkeypatch.setattr(hardware, "_CGROUP_ROOT", str(mount))
    monkeypatch.setattr(hardware, "_PROC_SELF_CGROUP", str(root / "proc-self-cgroup"))


@pytest.mark.parametrize(
    ("host", "membership", "cgroup", "expected"),
    [
        (64 * _GIB, _V2_PRIVATE, {}, 64 * _GIB),
        (64 * _GIB, _V2_PRIVATE, {"memory.max": "max\n", "memory.current": f"{_GIB}\n"}, 64 * _GIB),
        (
            64 * _GIB,
            _V2_PRIVATE,
            {
                "memory.max": f"{16 * _GIB}\n",
                "memory.current": f"{10 * _GIB}\n",
                "memory.stat": f"anon 1\ninactive_file {_GIB}\n",
            },
            7 * _GIB,
        ),
        (4 * _GIB, _V2_PRIVATE, {"memory.max": f"{16 * _GIB}\n", "memory.current": f"{_GIB}\n"}, 4 * _GIB),
        (
            64 * _GIB,
            _V2_HOST,
            {
                "system.slice/memory.max": f"{8 * _GIB}\n",
                "system.slice/memory.current": f"{6 * _GIB}\n",
                "system.slice/docker-c0.scope/memory.max": f"{32 * _GIB}\n",
                "system.slice/docker-c0.scope/memory.current": f"{_GIB}\n",
            },
            2 * _GIB,
        ),
        (
            64 * _GIB,
            _V1_DOCKER,
            {
                "memory/memory.limit_in_bytes": f"{12 * _GIB}\n",
                "memory/memory.usage_in_bytes": f"{4 * _GIB}\n",
                "memory/memory.stat": f"cache 9\ntotal_inactive_file {2 * _GIB}\ninactive_file 1\n",
            },
            10 * _GIB,
        ),
        (
            64 * _GIB,
            _V1_DOCKER,
            {"memory/memory.limit_in_bytes": _V1_UNLIMITED, "memory/memory.usage_in_bytes": f"{4 * _GIB}\n"},
            64 * _GIB,
        ),
        (None, _V2_PRIVATE, {"memory.max": f"{3 * _GIB}\n", "memory.current": f"{_GIB}\n"}, 2 * _GIB),
        (None, _V2_PRIVATE, {}, None),
    ],
    ids=[
        "no-cgroup-limit",
        "v2-unlimited",
        "v2-limit-less-usage-with-inactive-files-free",
        "meminfo-tighter-than-the-cgroup",
        "v2-ancestor-limit-binds-a-looser-child",
        "v1-limit",
        "v1-unlimited",
        "cgroup-without-meminfo",
        "neither-reads",
    ],
)
def test_available_memory_is_the_tightest_of_meminfo_and_every_cgroup_limit(
    monkeypatch, tmp_path, host, membership, cgroup, expected
):
    monkeypatch.setattr(hardware, "available_host_ram_bytes", lambda: host)
    _cgroups(monkeypatch, tmp_path, cgroup, membership)
    assert hardware.available_memory_bytes() == expected


@pytest.mark.parametrize(
    ("cgroup", "expected"),
    [
        ({"memory.max": "16 GiB\n", "memory.current": f"{_GIB}\n"}, 64 * _GIB),
        ({"memory.max": f"{16 * _GIB}\n", "memory.current": f"{_GIB}\n", "memory.stat": "inactive_file\n"}, 15 * _GIB),
    ],
    ids=["limit-not-a-number", "inactive-line-without-a-value"],
)
def test_a_cgroup_file_that_does_not_parse_reads_as_unknown(monkeypatch, tmp_path, cgroup, expected):
    monkeypatch.setattr(hardware, "available_host_ram_bytes", lambda: 64 * _GIB)
    _cgroups(monkeypatch, tmp_path, cgroup, _V2_PRIVATE)
    assert hardware.available_memory_bytes() == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
