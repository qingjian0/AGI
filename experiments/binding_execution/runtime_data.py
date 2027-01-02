"""Trace local writes/reads in selected CPython standard library functions.
Only trace the named modules while running internal deterministic workloads.
A label denotes the most recent successful local assignment, not influence
on the final return value. No source is executed from input data.
"""
import ast
import calendar
import difflib
import dis
import fractions
import functools
import hashlib
import heapq
import inspect
import io
import ipaddress
import pprint
import random
import re._parser
import statistics
import sys
import textwrap
import tokenize
from collections import defaultdict
from pathlib import Path


def workloads():
    # Bind each case when emitted, so deferred calls do not see the final loop state.
    r=random.Random(84481)
    for n in range(8,40):
        x=r.choices(range(31),k=n)
        s=' '.join('a'*i for i in x)
        yield 0,statistics,lambda x=x: (statistics.mean(x),statistics.quantiles(x),statistics.variance(x))
        yield 0,textwrap,lambda s=s,n=n: textwrap.wrap(s,width=n+3,break_long_words=True)
        yield 0,heapq,lambda n=n,x=x: heapq.nlargest(n//2,x)
        yield 0,calendar,lambda n=n: calendar.TextCalendar().formatmonth(2000+n,n%12+1)
        yield 0,fractions,lambda n=n: fractions.Fraction(n*331,70+n).limit_denominator(17)
        yield 0,re._parser,lambda n=n: re._parser.parse("([a-z]+|[0-9]{1,3})"*n,0)
        yield 1,pprint,lambda n=n,x=x: pprint.pformat([x,x[::-1]],width=n)
        yield 1,difflib,lambda x=x: difflib.SequenceMatcher(None,x,x[::-1]).get_opcodes()
        yield 1,ipaddress,lambda n=n: list(ipaddress.ip_network('10.0.0.0/24').subnets(prefixlen_diff=n%5))
        yield 1,inspect,lambda n=n: inspect.signature(textwrap.TextWrapper.__init__).bind_partial(None,n)
        yield 1,ast,lambda x=x: ast.unparse(ast.parse('a='+'+'.join(map(str,x))))
        yield 1,tokenize,lambda x=x: list(tokenize.generate_tokens(io.StringIO('a='+str(x)).readline))


@functools.lru_cache(None)
def instructions(code):
    return {i.offset:(i.opname,i.argval,i.positions.lineno or 0)
            for i in dis.get_instructions(code,adaptive=False)}


def collect(size=16):
    records=defaultdict(dict)
    fingerprints={}
    prior=sys.gettrace()
    def attach(frame,event,arg):
        if event!='call' or frame.f_globals.get('__name__')!=module.__name__:
            return None
        frame.f_trace_opcodes=True
        frame.f_trace_lines=False
        table=instructions(frame.f_code)
        history=[]
        last={}
        def trace(f,event,arg):
            if event=='exception':
                history.clear()
                last.clear()
            if event!='opcode':
                return trace
            op,key,line=table.get(f.f_lasti,('',None,0))
            if op=='STORE_FAST':
                last[key]=len(history)
                history.append((key,line))
            elif op in ('DELETE_FAST','LOAD_FAST_AND_CLEAR'):
                last.pop(key,None)
            elif op in ('LOAD_FAST','LOAD_FAST_CHECK') and key in last:
                distance=len(history)-1-last[key]
                if len(history)>=size and distance<size:
                    window=tuple(history[-size:][::-1])
                    assert window[distance][0]==key
                    sample=(key,window,line,distance)
                    records[split,module.__name__][sample]=None
            return trace
        return trace
    for split,module,work in workloads():
        if module.__name__ not in fingerprints:
            fingerprints[module.__name__]=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        try:
            sys.settrace(attach)
            work()
        finally:
            sys.settrace(prior)
    return {k:list(v) for k,v in records.items()},fingerprints


if __name__=='__main__':
    data,_=collect()
    for k,v in data.items():
        print(k,len(v),sum(r[-1]>0 for r in v))
