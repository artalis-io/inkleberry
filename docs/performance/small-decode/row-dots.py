# SPDX-License-Identifier: Apache-2.0
"""Generate the private core-1 depth-scoring experiment from the pinned test driver."""
from hashlib import sha256
import argparse
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--quad-host", choices=("control", "mix"),
                    help="Reproduce the core-1 AVX-512 four-row host or its channel-vectorized trial")
args = parser.parse_args()
source = sys.stdin.buffer.read()
quad = "262a382f90d213e34719df4d4e9cb6cf779a3fd8042f9e8aff5f4741d596181d"
# The namespace cleanup changed only the RMSNorm dispatch alias.
# Both pinned versions must generate the same historical quad binaries.
namespaced = "6681a8815a0478891e8fd8d473fcce0ce197b0ad8b6a12afacc1a97637c1d650"
if args.quad_host and sha256(source).hexdigest() not in (quad, namespaced):
    sys.exit("Expected the pinned four-row Small text driver")
if sha256(source).hexdigest() not in {
    quad, namespaced,
    "32b70b01728d8a13d2dedd332f899eb058ee1f8b61cef68ccd3fd46f7eac441c",
    "c59a5a0463e83d5eca63bd6ad7b5753fd5c3a45889b68d4dbc1407092f78166d",
}:
    sys.exit("Expected a pinned Small text driver")
s = source.decode()
i = s.index('    return ifn_cpu_depth_normalized(query')
j = s.index('\n}',i)
s = s[:i] + '''#ifdef IFN_SMALL_ROW_DOTS
    const float scale = 1.0f / sqrtf(IFN_SMALL_WIDTH);
    (void)decoded;
    memset(scores, 0, sizeof scores);
    switch (count) {
''' + ''.join(f"""    case {n}: {{
        {''.join(f'float a{k}=0; ' for k in range(n))}
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {{
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            {''.join(f'a{k}+=q*rows[{k}][d]; ' for k in range(n))}
        }}
        {''.join(f'scores[{k}]=a{k}; ' for k in range(n))}
        break;
    }}
""" for n in range(1, 10)) + '''    default: return IFN_INVALID_ARGUMENT;
    }
    float max=-INFINITY,total=0;
    for(size_t k=0;k<count;++k) {
        scores[k]*=scale;
        max=fmaxf(max,scores[k]);
    }
    for(size_t k=0;k<count;++k) {
        scores[k]=expf(scores[k]-max);
        total+=scores[k];
    }
    memset(out,0,sizeof live);
    for(size_t k=0;k<count;++k) {
        const float weight=scores[k]/total;
        for(size_t d=0;d<IFN_SMALL_WIDTH;++d)
            out[d]+=weight*rows[k][d];
    }
    return IFN_OK;
#else
''' + s[i:j] + '''
#endif''' + s[j:]
if args.quad_host:
    start = s.index('#ifdef IFN_SMALL_FRAME_GAIN')
    end = s.index('static ifn_status ifn_small_depth(', start)
    s = s[:start] + '#include "inkling2_small_frame_gain.h"\n' + s[end:]
    s = s.replace("IFN_SMALL_NORMALIZE(", "ifn_small_frame_gain(")
    if args.quad_host == "mix":
        start = s.index('    memset(out,0,sizeof live);')
        end = s.index('    return IFN_OK;', start)
        s = s[:start] + '    ifn_small_frame_mix(out, rows, scores, total, count);\n' + s[end:]
        helper = Path(__file__).with_name("frame-mix.h").read_text()
        start = s.index('static ifn_status ifn_small_depth(')
        s = s[:start] + helper[helper.index('__attribute__'):] + '\n\n' + s[start:]
sys.stdout.buffer.write(s.encode())
