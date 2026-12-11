#!/usr/bin/env python3
"""Generate synthetic Chrome-rendered vision fixtures and pin their image bytes."""
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
import argparse, hashlib, html, json, random, subprocess, tempfile
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--chrome', required=True, help='Chrome or Chromium executable')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir()
chrome = args.chrome
random.seed(38402160)
palette=['Ready','Queued','Review','Loaded','On hold']
tasks=[]
for variant in ('dispatch','warehouse'):
    rows=[]
    for i in range(24):
        row=[f'{variant[:3].upper()}-{7100+i}',random.choice(['North','West','River','Central']),
             f'{random.randrange(6,19):02}:{random.choice([0,5,10,20,25,30,40,45,50,55]):02}',
             random.choice(palette),f'{random.randrange(1,28)}', f'B{random.randrange(10,26):02}']
        rows.append(row)
    title='Dispatch board' if variant=='dispatch' else 'Warehouse outbound'
    grid=''.join('<tr>'+''.join(f'<td>{html.escape(v)}</td>' for v in row)+'</tr>' for row in rows)
    # Position the target table away from the top left. The native crop contains the
    # table header and enough rows for the selected lookups without zooming the crop.
    right='30' if variant=='dispatch' else '31'
    page='''<!doctype html><meta charset="utf-8"><style>
    *{box-sizing:border-box}body{margin:0;color:#1c3143;background:#edf2f6;font-family:Arial,sans-serif}
    header{background:#152c43;color:white;height:96px;font-size:30px;padding:27px 48px;display:flex;justify-content:space-between}
    aside{width:485px;top:96px;bottom:0;left:0;position:fixed;background:#f8fafc;padding:35px;font-size:24px;border-right:1px solid #d5e0e9}
    aside p{padding:10px 24px} h1{font-size:41px;margin:0 0 25px}
    main{position:absolute;left:550px;right:80px;top:170px}
    .cards{display:flex;gap:24px}.card{width:480px;background:white;padding:28px 32px;border-radius:12px;font-size:24px}
    .card strong{display:block;font-size:38px;margin-top:12px}
    .fleet{position:absolute;left:550px;top:450px;background:white;width:1390px;padding:30px;border-radius:12px}
    .fleet p{font-size:23px;border-bottom:1px solid #e3eaf0;padding:16px}
    .right{position:absolute;left:2140px;top:450px;width:1440px;background:white;padding:30px 34px;border-radius:12px}
    h2{font-size:28px;margin:0 0 22px}table{border-collapse:collapse;font-size:20px;table-layout:fixed;width:1120px}
    th,td{height:39px;border-bottom:1px solid #dce5ec;padding:0 13px;text-align:left}
    th{background:#e8f1f8;font-size:19px;color:#294c67}tr:nth-child(even){background:#f5f8fa}
    </style>'''
    page+=f'<header><span>Transit workspace</span><span>SHIFT {right} · OPERATIONS</span></header>'
    page+='<aside><p>Overview</p><p>Dispatch</p><p>Loads</p><p>Yard</p><p>Reports</p></aside>'
    page+=f'<main><h1>{title}</h1><div class="cards"><div class="card">Scheduled<strong>24</strong></div><div class="card">On time<strong>21</strong></div><div class="card">Needs review<strong>3</strong></div></div></main>'
    page+='<div class="fleet"><h2>Shift activity</h2>'+''.join(f'<p>Lane {i+1:02} · {random.choice(palette)} · Coordinator {random.choice(["Alex","Sam","Noor","Taylor"])}</p>' for i in range(16))+'</div>'
    page+='<div class="right"><h2>Outbound schedule</h2><table><thead><tr><th>Load ID</th><th>Region</th><th>Departure</th><th>Status</th><th>Pallets</th><th>Dock</th></tr></thead><tbody>'+grid+'</tbody></table></div>'
    (out/f'{variant}.html').write_text(page)
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([chrome,'--headless','--disable-gpu','--hide-scrollbars','--no-first-run',
            '--force-device-scale-factor=1','--window-size=3840,2160','--user-data-dir='+profile,
            '--screenshot='+str(out/f'{variant}-uhd.png'),(out/f'{variant}.html').as_uri()],
            check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run(['magick',str(out/f'{variant}-uhd.png'),'-strip','-resize','1920x1080',
                    'PNG24:'+str(out/f'{variant}-1080.png')],check=True)
    subprocess.run(['magick',str(out/f'{variant}-uhd.png'),'-crop','1280x640+2140+450',
                    '+repage','-strip','PNG24:'+str(out/f'{variant}-crop.png')],check=True)
    for i,field,column in [(1,'Departure',2),(5,'Dock',5),(10,'Status',3)]:
        row=rows[i]
        tasks.append(dict(id=variant+'-'+field.lower(),fixture=variant,answer=row[column],
             question=f'In the Outbound schedule, what is the exact {field} for load {row[0]}? Return the value only. If you cannot read it, return UNKNOWN.'))
cases=[]
def asset(file):
    return {'file': file, 'sha256': hashlib.sha256((out / file).read_bytes()).hexdigest()}

for task in tasks:
    for mode in ('uhd', '1080', 'crop'):
        cases.append(dict(id=f"{task['id']}-{mode}", category=f'dense-table-{mode}',
                          question=task['question'], answer=task['answer'],
                          images=[asset(f"{task['fixture']}-{mode}.png")]))

cases.extend([
    dict(id='absent-load', category='abstention',
         question='What is the exact departure time for load DIS-7999? If that load ID is not in this screenshot, return UNKNOWN.',
         answer='UNKNOWN', images=[asset('dispatch-crop.png')]),
    dict(id='outside-crop', category='abstention',
         question='What is the shift number in the page banner? If the banner is not visible, return UNKNOWN.',
         answer='UNKNOWN', images=[asset('warehouse-crop.png')]),
    dict(id='undisplayed-field', category='abstention',
         question='What is the driver phone number for load DIS-7101? If the phone number is not shown, return UNKNOWN.',
         answer='UNKNOWN', images=[asset('dispatch-crop.png')]),
])
(out/'suite.json').write_text(json.dumps(dict(format_version=1, cases=cases),indent=2)+'\n')
