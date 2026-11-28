"""No expected answers enter this container; return actual values and mutation flags."""
import copy
import json
from pathlib import Path
ns={}
exec(compile(Path('/work/candidate.py').read_text(),'candidate.py','exec'),ns)
function=ns['solve']
inputs=json.loads(Path('/work/inputs.json').read_text())
results=[]
for original in inputs:
    argument=copy.deepcopy(original)
    value=function(argument)
    results.append(dict(value=value,mutated=argument!=original))
print(json.dumps(results,allow_nan=False,separators=(',',':')))
