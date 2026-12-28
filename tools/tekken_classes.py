# SPDX-License-Identifier: Apache-2.0
"""Expand pinned Unicode 16 category transitions for Nano's Tekken v15 regex."""
import argparse
import hashlib
from pathlib import Path


TABLE = Path(__file__).resolve().parents[1] / 'config/nano/tekken-16.txt'
UCD_SHA256 = 'ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f'
TABLE_SHA256 = '30e851cda11d78c281265a3d09e26eea0b0890ad61935013817ee136f330c437'
FLAGS = {
    'O': '0',
    'S': 'IFN_T_SPACE',
    'N': 'IFN_T_NUMBER',
    'M': 'IFN_T_UPPER | IFN_T_LOWER',
    'U': 'IFN_T_LETTER | IFN_T_UPPER',
    'L': 'IFN_T_LETTER | IFN_T_LOWER',
    'A': 'IFN_T_LETTER | IFN_T_UPPER | IFN_T_LOWER',
}


def category(cp, name):
    if name.startswith('Z') or cp in (9, 10, 11, 12, 13, 133):
        return 'S'
    if name.startswith(('M', 'N')):
        return name[0]
    if name.startswith('L'):
        return 'L' if name == 'Ll' else 'U' if name in ('Lu', 'Lt') else 'A'
    return 'O'


def regenerate(path):
    """Offline only. UnicodeData.txt uses inclusive First/Last range pairs."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != UCD_SHA256:
        raise SystemExit('expected Unicode 16.0.0 UnicodeData.txt')
    classes = ['O'] * 0x110000
    for line in data.decode('utf-8').splitlines():
        code, name, kind = line.split(';', 3)[:3]
        cp = int(code, 16)
        if name.endswith(', First>'):
            first = cp
            continue
        if not name.endswith(', Last>'):
            first = cp
        classes[first:cp + 1] = [category(cp, kind)] * (cp + 1 - first)
    entries = [f'{i:04X}{tag}' for i, tag in enumerate(classes)
               if not i or classes[i - 1] != tag]
    return ''.join(' '.join(entries[i:i + 12]) + '\n'
                   for i in range(0, len(entries), 12)).encode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--regenerate', type=Path, metavar='UnicodeData.txt')
    args = parser.parse_args()
    table = regenerate(args.regenerate) if args.regenerate else TABLE.read_bytes()
    if hashlib.sha256(table).hexdigest() != TABLE_SHA256:
        raise SystemExit('unexpected Tekken Unicode 16 category table')
    if args.regenerate:
        args.output.write_bytes(table)
        return
    lines = ['/* Unicode 16.0.0. See config/nano/LICENSE. */']
    for entry in table.decode('ascii').split():
        lines.append(f'{{{int(entry[:-1], 16)}u, {FLAGS[entry[-1]]}}},')
    args.output.write_bytes(('\n'.join(lines) + '\n').encode('ascii'))


if __name__ == '__main__':
    main()
