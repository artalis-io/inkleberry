#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Linux lab only. Start the harness AND its trusted children together.
set -euo pipefail
umask 077
if (( EUID == 0 || $# == 0 )); then
    echo "Expected an unprivileged user and a qualification command" >&2
    exit 2
fi
parent=$(readlink /proc/self/ns/net)
check='
import os, socket, sys
from pathlib import Path
status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
if os.geteuid() == 0 or int(status["NoNewPrivs"]) != 1 or any(
    int(status[k], 16) for k in ("CapEff", "CapPrm", "CapInh", "CapBnd", "CapAmb")
):
    sys.exit("privilege check failed")
namespace = os.readlink("/proc/self/ns/net")
if namespace == sys.argv[1] or socket.if_nameindex() != [(1, "lo")]:
    sys.exit("expected private loopback")
print(namespace, file=sys.stderr)
os.execvp(sys.argv[2], sys.argv[2:])
'
# Keep capabilities only for bringing up lo inside the new namespace.
exec unshare --user --map-user="$(id -u)" --map-group=hs-metrics --net --keep-caps bash -euc '
    ip link set lo up
    ip -br addr >&2
    exec setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all \
        python3 -I -B -c "$@"
' lab "$check" "$parent" "$@"
