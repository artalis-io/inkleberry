#!/usr/bin/env python3
"""GB10 telemetry must distinguish unavailable VRAM from measured zero."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import qualify_http as q

MEMORY='MemTotal: 125829120 kB\nMemAvailable: 83886080 kB\n'


class Telemetry(unittest.TestCase):
    def test_numeric_device_memory_is_unchanged(self):
        a=q.device_sample('NVIDIA RTX PRO 6000, 17184, 98, 250.5, 65')
        self.assertEqual(a['vram_mib'],17184)
        self.assertEqual(q.device_memory_growth(dict(a,vram_mib=17190),a),6)
        self.assertEqual(a['gpu_memory_kind'],'dedicated')
    def test_only_gb10_can_use_unavailable_memory_with_real_headroom(self):
        a=q.device_sample('NVIDIA GB10, [N/A], 90, 50.2, 60',MEMORY)
        self.assertIsNone(a['vram_mib']);self.assertEqual(a['gpu_memory_kind'],'unified')
        self.assertEqual(a['system_memory_available_mib'],81920)
        self.assertIsNone(q.device_memory_growth(a,a))
        for name in ['NVIDIA RTX PRO 6000','Unknown','NVIDIA GB10 fake']:
            with self.assertRaises(ValueError):q.device_sample(name+', [N/A], 0, 50, 60',MEMORY)
    def test_missing_low_or_malformed_headroom_fails_closed(self):
        for info in [None,'','MemTotal: 1 kB\nMemAvailable: 2 kB',
                     MEMORY.replace('83886080','8388607'),MEMORY.replace('kB','MB'),
                     MEMORY.replace('83886080','NaN')]:
            with self.assertRaises(ValueError):q.device_sample('NVIDIA GB10, N/A, 0, 50, 60',info)
    def test_malformed_device_values_are_not_zeroed(self):
        for line in ['NVIDIA GB10, unknown, 0, 50, 60','NVIDIA GB10, N/A, NaN, 50, 60',
                     'NVIDIA GB10, N/A, -1, 50, 60','NVIDIA GB10, N/A, 0, Inf, 60',
                     'NVIDIA GB10, N/A, 0, 50']:
            with self.assertRaises(ValueError):q.device_sample(line,MEMORY)
    def test_memory_kind_changes_or_fabricated_zero_are_rejected(self):
        a=q.device_sample('NVIDIA GB10, N/A, 0, 50, 60',MEMORY)
        for bad in [dict(a,vram_mib=0),dict(a,gpu_name='Other'),dict(a,system_memory_available_mib=math.nan),
                    dict(a,system_memory_available_mib=8191),dict(vram_mib=None),dict(vram_mib=100)]:
            with self.assertRaises(ValueError):q.device_memory_growth(bad,a)
        for bad in [None,-1,math.inf]:
            with self.assertRaises(ValueError):q.device_memory_growth(dict(vram_mib=bad),dict(vram_mib=100))
    def test_sampler_records_process_rss_separately_from_system_headroom(self):
        with patch.object(Path,'is_dir',return_value=False),patch.object(Path,'read_text',return_value=MEMORY),\
                patch.object(q.subprocess,'check_output',side_effect=['512000','NVIDIA GB10, N/A, 90, 50, 60']) as command:
            result=q.resource_sample(123,'GPU-fixture')
        self.assertEqual(result['rss_mib'],500);self.assertIsNone(result['vram_mib'])
        self.assertEqual(result['system_memory_available_mib'],81920)
        self.assertIn('name,memory.used,utilization.gpu,power.draw,temperature.gpu',command.call_args.args[0][-2])


if __name__=='__main__':unittest.main()
