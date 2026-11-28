"""Task correctness only; engine output and task answers meet here, outside inference."""
import collections
import json
import re
from sandbox import run_code


def unique(pairs):
    value={}
    for key,item in pairs:
        if key in value:raise ValueError('Duplicate JSON key')
        value[key]=item
    return value


def strict_equal(a,b):
    if type(a) is not type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(strict_equal(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(strict_equal(x,y) for x,y in zip(a,b))
    return a==b


def answer(receipt,budget):
    if (type(receipt.get('status')) is not int or receipt['status']!=0 or
            type(receipt.get('finish')) is not int or receipt['finish']!=1 or receipt.get('overflow') is not False or
            type(receipt.get('generated_tokens')) is not int or not 0<receipt['generated_tokens']<=budget or
            receipt.get('utf8_replacements')!=0 or receipt.get('reused_tokens')!=0):
        raise ValueError('Engine error, incomplete output, invalid UTF-8 or task cache contamination')
    text=receipt.get('content');reasoning=receipt.get('reasoning')
    if not isinstance(text,str) or not isinstance(reasoning,str) or not text.strip():raise ValueError('Empty or malformed final answer')
    raw=text+' '+reasoning
    if '\ufffd' in raw or any(ord(c)<32 and c not in '\n\r\t' for c in raw):raise ValueError('Invalid text')
    words=re.findall(r'\w+',raw.lower())
    grams=collections.Counter(tuple(words[i:i+8]) for i in range(max(0,len(words)-7)))
    if grams and max(grams.values())>=16:raise ValueError('Repeated eight-word sequence; inspect possible runaway output')
    return text.strip()


def score(task,receipt,budget,image=None):
    try:
        text=answer(receipt,budget)
        if task['kind']=='exact':
            if text!=task['expected']:raise ValueError('Exact answer mismatch')
        elif task['kind']=='integer':
            if not re.fullmatch(r'[+-]?[0-9]+',text) or int(text)!=task['expected']:
                raise ValueError('Incorrect integer answer or invalid format')
        elif task['kind']=='json':
            value=json.loads(text,object_pairs_hook=unique,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Non-finite JSON')))
            if not strict_equal(value,task['expected']):raise ValueError('JSON values/schema/types mismatch')
        elif task['kind']=='code':
            if image is None:raise RuntimeError('Code sandbox required; never execute on host')
            result=run_code(text,task,image)
            for actual,expected in zip(result,task['expected']):
                if not isinstance(actual,dict) or set(actual)!={'value','mutated'} or actual['mutated'] is not False or not strict_equal(actual['value'],expected):
                    raise ValueError('Hidden code test failed or input mutated')
        else:raise RuntimeError('Unknown scoring contract')
        return dict(id=task['id'],category=task['category'],passed=True,reason=None)
    except (ValueError,SyntaxError,KeyError,TypeError,RecursionError) as error:
        return dict(id=task['id'],category=task['category'],passed=False,reason=str(error)[:1500])
