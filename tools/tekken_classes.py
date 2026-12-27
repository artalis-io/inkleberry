# SPDX-License-Identifier: Apache-2.0
"""Emit compact Unicode category runs for the qualification tokenizer."""
from pathlib import Path
import sys
import unicodedata


def category(cp):
    name = unicodedata.category(chr(cp))
    if name.startswith('N'):
        return 'IFN_T_NUMBER'
    if name.startswith('M'):
        return 'IFN_T_UPPER | IFN_T_LOWER'
    if name.startswith('L'):
        flags = ['IFN_T_LETTER']
        if name != 'Ll':
            flags.append('IFN_T_UPPER')
        if name not in ('Lu', 'Lt'):
            flags.append('IFN_T_LOWER')
        return ' | '.join(flags)
    if name.startswith('Z') or cp in (9, 10, 11, 12, 13, 133):
        return 'IFN_T_SPACE'
    return '0'


if __name__ == '__main__':
    previous = None
    with Path(sys.argv[1]).open('w', encoding='ascii') as out:
        print('/* Unicode', unicodedata.unidata_version, '*/', file=out)
        for cp in range(0x110000):
            current = category(cp)
            if current != previous:
                print(f'{{{cp}u, {current}}},', file=out)
                previous = current
