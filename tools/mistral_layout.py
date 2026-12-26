# SPDX-License-Identifier: Apache-2.0
"""Expected physical roles for Nano preview 001e8a39, independent of the shard index."""

PATTERN = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'


def layout():
    roles = {}

    def add(key, *shape, dtype='BF16'):
        if key in roles:
            raise ValueError(f'duplicate expected role {key}')
        roles[key] = dtype, shape

    def scaled(key, rows, columns):
        add(key+'.weight', rows, columns)
        add(key+'.qscale_weight', rows, columns//32, dtype='F32')

    def residual(prefix):
        add(prefix+'_norm.weight', 3072)
        for field in ('reader.read_logit', 'writer.write_logit', 'writer.discount.retention_logit'):
            add(prefix+'_connection.'+field, 3)

    def sparse(prefix):
        for name, rows, columns in [('wq', 4096, 3072), ('wk', 256, 3072),
                                    ('wv', 256, 3072), ('wo', 3072, 4096)]:
            scaled(prefix+name, rows, columns)
        index = prefix+'indexer.'
        scaled(index+'wq_b', 512, 3072)
        add(index+'wk.weight', 128, 3072)
        add(index+'weights_proj.weight', 4, 3072)
        for suffix in ('weight', 'bias'):
            add(index+'k_norm.'+suffix, 128)
            add(index+'q_input_norm.'+suffix, 3072)

    def gdp(prefix):
        for name, width in [('q', 3072), ('k', 9216), ('v', 4608)]:
            add(prefix+'w'+name+'.weight', width, 3072)
            add(prefix+name+'_conv1d.weight', width, 4)
        add(prefix+'decay.A_log', 24)
        add(prefix+'decay.dt_bias', 24)
        add(prefix+'w_beta.weight', 72, 3072)
        add(prefix+'w_decay.weight', 24, 3072)
        add(prefix+'o_norm.weight', 1536)
        add(prefix+'wo.weight', 3072, 1536)
        add(prefix+'wo_gate.weight', 1536, 3072)

    def moe(prefix):
        add(prefix+'gate.weight', 512, 3072)
        add(prefix+'router_biases', 512, dtype='F32')
        add(prefix+'routed_expert_down_proj.weight', 768, 3072)
        add(prefix+'routed_expert_norm.weight', 768)
        add(prefix+'routed_expert_up_proj.weight', 3072, 768)
        add(prefix+'shortcut_moe_pre_norm.weight', 3072)
        scaled(prefix+'shared_experts.w1', 4096, 3072)
        scaled(prefix+'shared_experts.w2', 3072, 4096)
        for expert in range(512):
            base = f'{prefix}experts.{expert}.'
            for name, rows, columns in [('w1', 4096, 768), ('w2', 768, 4096)]:
                add(base+name+'.weight', rows, columns//2, dtype='U8')
                add(base+name+'.weight_scale', rows, columns//32, dtype='U8')

    add('tok_embeddings.weight', 262144, 3072)
    add('norm.weight', 3072)
    add('output.weight', 262144, 3072)
    add('wide_residual_readout.read_logit', 3)
    for i, kind in enumerate(PATTERN):
        # Routed FFNs share the preceding mixer key. Dense FFNs keep their own index.
        prefix = f'layers.{i-1 if kind == "E" else i}.'
        if kind in 'M*':
            residual(prefix+'attention')
            mixer = gdp if kind == 'M' else sparse
            mixer(prefix+'attention.')
        else:
            residual(prefix+'ffn')
            if kind == '-':
                scaled(prefix+'ffn.ffn.w1', 12288, 3072)
                scaled(prefix+'ffn.ffn.w2', 3072, 12288)
            elif kind == 'E':
                moe(prefix)
                add(prefix+'shortcut_moe_reader.read_logit', 3)
            else:
                raise ValueError(f'unknown sublayer {kind}')

    # Account for the excluded heads so no unexpected tensors can pass unnoticed.
    sparse('mtp_layers.0.attention.')
    moe('mtp_layers.0.')
    for name in ('mtp_layers.0.attention_norm', 'mtp_layers.0.ffn_norm',
                 'mtp_norm', 'mtp_norm_e', 'mtp_norm_h'):
        add(name+'.weight', 3072)
    scaled('mtp_linear', 3072, 6144)
    add('vision_encoder.ln_pre.weight', 2048)
    add('vision_encoder.patch_conv.weight', 2048, 3, 14, 14)
    for i in range(30):
        base = f'vision_encoder.transformer.layers.{i}.'
        for name in ('wq', 'wk', 'wv', 'wo'):
            add(base+'attention.'+name+'.weight', 2048, 2048)
        add(base+'attention_norm.weight', 2048)
        add(base+'ffn_norm.weight', 2048)
        for name in ('w1', 'w3'):
            add(base+'feed_forward.'+name+'.weight', 6144, 2048)
        add(base+'feed_forward.w2.weight', 2048, 6144)
    add('patch_merger.merging_layer.weight', 2048, 8192)
    add('pre_mm_projector_norm.weight', 2048)
    add('vision_language_adapter.w_in.weight', 3072, 2048)
    add('vision_language_adapter.w_out.weight', 3072, 3072)
    return roles
