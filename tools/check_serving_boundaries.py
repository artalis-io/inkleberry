#!/usr/bin/env python3
"""Guard the replaceable transport boundary; this is lexical, not a C proof."""
from pathlib import Path
import re
import sys
from check_audit_boundaries import strip
ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    generic = [root/'src/serving/core.c', *sorted((root/'src/serving/http').glob('*.c')),
               root/'include/serving/ifn_serving.h', root/'include/serving/ifn_http.h',
               root/'include/serving/ifn_transport.h', root/'include/serving/ifn_tools.h']
    for path in generic:
        text = path.read_text()
        if re.search(r'(?<![.>])\b(?:printf|fprintf|puts|fputs|fwrite|fopen|open|write|pthread_create|pthread_cancel|ifn_serve_log_\w*)\s*\(', strip(text)):
            raise ValueError('Direct logging/I/O or owned thread above composition root: ' + str(path))
        if re.search(r'#\s*include\s*[<"][^>"\n]*(?:serve_log|examples/|apps/)', text):
            raise ValueError('Composition-root log sink above application boundary: ' + str(path))
        if re.search(r'#\s*include\s*[<"][^>"\n]*(?:keel|cuda|systemd|tools_inkling|engine_|internal\.h)', text, re.I):
            raise ValueError('Network/private-engine header above adapter: ' + str(path))
        if re.search(r'\b(?:ifn_inkling_tools_api|Kl[A-Z]\w*|kl_\w+|sd_notify|sd_watchdog_enabled|ifn_transport_keel_api)\b', strip(text)):
            raise ValueError('Concrete backend concept above adapter: ' + str(path))
    for path in sorted((root/'src/serving/tools').glob('*.c')):
        text=path.read_text()
        if re.search(r'#\s*include\s*[<"][^>"\n]*(?:keel|cuda|ifn_http|ifn_transport|engine_|internal\.h)',text,re.I):
            raise ValueError('Network/private engine dependency in model adapter: '+str(path))
        if re.search(r'\b(?:kl_\w+|ifn_http_\w+|ifn_serving_\w+|ifn_infer_request_\w+)\s*\(',strip(text)):
            raise ValueError('Network/scheduler/provider execution in model adapter: '+str(path))
    adapter = root/'src/serving/transports/keel/transport.c'
    if re.search(r'#\s*include\s*[<"][^>"\n]*(?:yyjson|engine_|internal\.h)', adapter.read_text()):
        raise ValueError('Protocol/private inference dependency in network adapter')
    if re.search(r'\b(?:yyjson_\w+|ifn_serving_\w+|ifn_infer_request_\w+)\s*\(', strip(adapter.read_text())):
        raise ValueError('Protocol/scheduler/provider work in network adapter')
    return len(generic) + 1


if __name__ == '__main__':
    try:
        print('Serving transport boundaries verified:', verify(ROOT), 'modules/headers')
    except (OSError, ValueError) as error:
        sys.exit(str(error))
