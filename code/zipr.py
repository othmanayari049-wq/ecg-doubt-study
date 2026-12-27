"""Read single files out of the 36 GB MIMIC-IV-ECG zip with HTTP range requests."""
import requests, struct, zlib, time, os, threading
U='https://huggingface.co/datasets/PhurinutR/MIMIC-IV-ECG/resolve/main/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip'
_l=threading.Lock(); _u=[None,0]; _t=threading.local()
def url():
    with _l:
        if time.time()-_u[1]>1500:
            r=requests.get(U,headers={'Range':'bytes=0-0'},timeout=60,stream=True); r.raise_for_status(); _u[0]=r.url; _u[1]=time.time(); _u.append(int(r.headers['Content-Range'].split('/')[1])) if len(_u)<3 else None; r.close()
        return _u[0]
def get(a,b):
    if not hasattr(_t,'s'): _t.s=requests.Session()
    for k in range(6):
        try:
            r=_t.s.get(url(),headers={'Range':f'bytes={a}-{b-1}'},timeout=120)
            if r.status_code==206 and len(r.content)==b-a: return r.content
            time.sleep(5*(k+1))
        except requests.RequestException: time.sleep(5*(k+1))
    raise IOError((a,b))
def size(): url(); return _u[2]
def directory(path='mimic/cd.bin'):
    if not os.path.exists(path):
        n=size(); t=get(n-200000,n); i=t.rfind(b'PK\x06\x06'); cs,co=struct.unpack('<QQ',t[i+40:i+56]); print('central directory',cs,'at',co,flush=True)
        with open(path,'wb') as f:
            for a in range(co,co+cs,32<<20): f.write(get(a,min(a+(32<<20),co+cs)))
    return open(path,'rb').read()
def entries(b):
    p=0
    while b[p:p+4]==b'PK\x01\x02':
        m,=struct.unpack('<H',b[p+10:p+12]); cs,us,nl,xl,cl=struct.unpack('<IIHHH',b[p+20:p+34]); off,=struct.unpack('<I',b[p+42:p+46]); name=b[p+46:p+46+nl].decode(); x=b[p+46+nl:p+46+nl+xl]
        if 0xffffffff in(cs,us,off):
            q=0
            while q<len(x):
                h,l=struct.unpack('<HH',x[q:q+4])
                if h==1:
                    v=list(struct.unpack(f'<{l//8}Q',x[q+4:q+4+l//8*8]))
                    if us==0xffffffff: us=v.pop(0)
                    if cs==0xffffffff: cs=v.pop(0)
                    if off==0xffffffff: off=v.pop(0)
                q+=4+l
        yield name,m,cs,us,off; p+=46+nl+xl+cl
def read(e):
    name,m,cs,us,off=e; h=get(off,off+30+len(name)+400+cs) if cs<5e6 else None
    if h is None: hh=get(off,off+30); nl,xl=struct.unpack('<HH',hh[26:30]); s=off+30+nl+xl; h=b''.join(get(a,min(a+(16<<20),s+cs)) for a in range(s,s+cs,16<<20)); d=h
    else: nl,xl=struct.unpack('<HH',h[26:30]); d=h[30+nl+xl:30+nl+xl+cs]
    d=zlib.decompress(d,-15) if m==8 else d; assert len(d)==us; return d
