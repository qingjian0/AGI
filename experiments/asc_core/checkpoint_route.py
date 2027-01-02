"""Paired checkpoint routing on held-out CPython modules."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import torch
import calibrate_route as cr
from calibrate_route import h

NEW = """asyncio/tasks asyncio/streams asyncio/events asyncio/futures asyncio/locks
asyncio/subprocess asyncio/runners asyncio/queues asyncio/transports
email/message email/parser email/policy email/generator email/_header_value_parser
http/cookiejar logging/handlers logging/config multiprocessing/connection
multiprocessing/process multiprocessing/managers multiprocessing/queues
unittest/loader unittest/runner unittest/suite unittest/result
xml/dom/minidom xml/sax/handler xmlrpc/client xmlrpc/server
urllib/response urllib/error concurrent/futures/thread concurrent/futures/process
socketserver ssl imaplib nntplib
_pydecimal
html/entities html
doctest
symtable
pickletools
pyclbr copyreg
nturl2path
encodings/idna encodings/punycode
wsgiref/handlers wsgiref/headers wsgiref/simple_server""".split()


def collect(local):
    torch.set_num_threads(1)
    model,_ = cr.load_model(local)
    original = h.EXTRA
    assert not set(NEW).intersection(h.TRAIN+h.TEST+h.FRESH+original)
    try:
        h.EXTRA = original+NEW
        data = h.prepare()
    finally:
        h.EXTRA = original
    assert data[1][:3] == [2147,394,775]
    x,flags,sizes = cr.features_for(model,data)
    return x.tolist(),flags.tolist(),sizes


def run(saved=None):
    with ProcessPoolExecutor(2) as pool:
        window,full = [(torch.tensor(x),torch.tensor(flags),sizes)
                       for x,flags,sizes in pool.map(collect,[True,False])]
    assert window[2] == full[2]
    t,f,e = full[2]
    start = t+f+649
    assert e>649
    cases = dict(window=window,full=full)
    params = saved or {k:cr.fit(x[:t],flags[:,:t]) for k,(x,flags,_) in cases.items()}
    result = {}
    for k,(x,flags,_) in cases.items():
        result[k] = {}
        for source,p in params.items():
            old = cr.report((x[:start],flags[:,:start],[t,f,649]),p)
            new = cr.report((x[start:],flags[:,start:],[0,e-649,0]),p)
            result[k][source] = dict(previous=old['combined'],new=new['combined'],
                                     missing=new['missing'],present=new['present'])
        assert result[k]['window']['previous'] == json.loads(
            Path('route-calibration.json').read_text())[k]['combined']
    return dict(modules=NEW,fields=['correct','changed','rescued','broken'],
                params=params,results=result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    if '--replay' in sys.argv:
        saved = json.loads(Path('checkpoint-route.json').read_text())
        assert run(saved['params']) == saved
        print('replay passed')
    else:
        print(json.dumps(run()))
