# SPDX-License-Identifier: Apache-2.0
"""Generate the private core-1 depth-scoring experiment from the pinned test driver."""
from hashlib import sha256
import sys

source = sys.stdin.buffer.read()
if sha256(source).hexdigest() not in {
    "32b70b01728d8a13d2dedd332f899eb058ee1f8b61cef68ccd3fd46f7eac441c",
    "c59a5a0463e83d5eca63bd6ad7b5753fd5c3a45889b68d4dbc1407092f78166d",
}:
    sys.exit("Expected the pinned c346388 or frame-gain Small text driver")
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
sys.stdout.buffer.write(s.encode())
