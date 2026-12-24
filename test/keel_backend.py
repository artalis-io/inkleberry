#!/usr/bin/env python3
"""Check the outer archive dependency, including switches back to older objects."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def main(make, ar, cc):
    default = 'epoll' if sys.platform.startswith('linux') else 'kqueue'
    env = os.environ.copy()
    for key in ('MAKEFLAGS', 'MAKEOVERRIDES', 'MFLAGS', 'BACKEND'):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix='ifn-keel-') as tmp:
        archive = Path(tmp) / 'libkeel.a'
        previous = None
        for selector in ('pollcomp', 'poll', 'poll', 'pollcomp', ''):
            command = [*shlex.split(make), '-j4', '-s', 'BUILD_DIR=' + tmp, 'CC=' + cc]
            if selector:
                command.append('BACKEND=' + selector)
            subprocess.run([*command, str(archive)], env=env, check=True)
            members = subprocess.check_output([*shlex.split(ar), 't', archive], text=True)
            events = sorted(m for m in members.splitlines()
                            if m.startswith('event_') and m not in ('event_ctx.o', 'event_dispatch.o'))
            expected = ['event_' + (selector or default) + '.o']
            if selector == 'pollcomp':
                expected.append('event_pollcomp_builtin.o')
            if events != expected:
                raise SystemExit(f'Expected {expected}, found {events}')
            stamp = archive.stat().st_mtime_ns
            if previous == selector and stamp != last_stamp:
                raise SystemExit('Unchanged backend rebuilt the archive')
            previous, last_stamp = selector, stamp
    print('Keel archive switches both ways, reuses unchanged builds and restores the default')


if __name__ == '__main__':
    main(*sys.argv[1:])
