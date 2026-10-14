"""Independent scalar mathematical AdamW checks; production only via a probe.

Binary fixtures and actual probe output are temporary. Expected moments use
double scalar arithmetic; quantization independently scans midpoint bounds.
No production or native-oracle function computes expected values.
"""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

f32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
B1,B2,LR,WD,EPS=map(f32,(.9,.999,.001,.01,1e-8))
R1,R2=f32(1-B1),f32(1-B2)
MM=list(map(f32,[-.8875,-.6625,-.4375,-.2125,-.0775,-.0325,-.0055,0,.0055,.0325,.0775,.2125,.4375,.6625,.8875,1]))
MB=list(map(f32,[-.775,-.55,-.325,-.145,-.055,-.019,-.00275,.00275,.019,.055,.145,.325,.55,.775,.94375]))
VB=[(2*i+3)/32 for i in range(15)]
pack=lambda a:struct.pack('<'+'f'*len(a),*a)
def code(x,mid):
    for i,bound in enumerate(mid):
        if x<=bound:return i
    return 15

def quantized_expected(p,g,ms,vs,m,v,steps,repeat):
    p,ms,vs,m,v=[list(a) for a in (p,ms,vs,m,v)]
    n=len(m)
    for _ in range(repeat):
        for t in range(1,steps+1):
            correction=math.sqrt(1-B2**t)
            for block,first in enumerate(range(0,n,64)):
                last=min(n,first+64);moments=[];variances=[]
                for j in range(2*first,2*last):
                    shift=4*(j%2)
                    moment=B1*MM[(m[j//2]>>shift)&15]*ms[block]+R1*g[j]
                    variance=B2*((((v[j//2]>>shift)&15)+1)/16)*vs[block]+R2*g[j]**2
                    p[j]=p[j]*(1-LR*WD)-(LR/(1-B1**t))*moment/(math.sqrt(variance)/correction+EPS)
                    moments.append(moment);variances.append(variance)
                ms[block]=max(0,*moments);vs[block]=max(0,*variances)
                for lane,i in enumerate(range(first,last)):
                    # Source high nibble is discarded. Right values still affect scale/p.
                    m[i]=code(moments[2*lane]/ms[block],MB)
                    v[i]=code(variances[2*lane]/vs[block],VB)
    return p,ms,vs,m,v

def full_expected(p,g,m,v,steps,repeat,step_style):
    p,m,v=[list(a) for a in (p,m,v)]
    for _ in range(repeat):
        for t in range(1,steps+1):
            for i,gradient in enumerate(g):
                m[i]=B1*m[i]+R1*gradient
                v[i]=B2*v[i]+R2*gradient*gradient
                if step_style:
                    p[i]=p[i]*f32(1-LR*WD)-(LR/(1-B1**t))*m[i]/(math.sqrt(v[i])/math.sqrt(1-B2**t)+EPS)
                else:
                    p[i]-=LR*((m[i]/(1-B1**t))/(math.sqrt(v[i]/(1-B2**t))+EPS)+WD*p[i])
    return p,m,v

def floats(data,offset,n):return list(struct.unpack_from('<'+'f'*n,data,offset))
def compare(actual,expected):
    assert len(actual)==len(expected)
    maximum=0.
    for a,b in zip(actual,expected):
        assert math.isfinite(a) and math.isfinite(b)
        error=abs(a-b);maximum=max(maximum,error)
        assert error<=1e-3,(a,b,error)
    return maximum

def main():
    probe=Path(sys.argv[1]).resolve();records=[];maximum=0;values=0
    mapping=subprocess.run([str(probe),'mapping'],check=True,capture_output=True,text=True).stdout.splitlines()
    assert len(mapping)==90
    for index,line in enumerate(mapping):
        kind,mid,actual=map(int,line.split());side=index%3
        assert actual==mid+(side==2),(line,side)
    with tempfile.TemporaryDirectory(prefix='adamw-independent-') as temp:
        path=Path(temp)
        for mode in ('quantized','full','full-step'):
            for n in (1,2,63,64,65,129):
                steps,repeat=7,2
                count=2*n if mode=='quantized' else n
                p=[f32(.2+(j%13)*.07) for j in range(count)]
                g=[f32(.03+(j%11)*.037) for j in range(count)]
                if mode=='quantized':
                    ms=[f32(.4+(j%7)*.11) for j in range(2*n)]
                    vs=[f32(.3+(j%5)*.13) for j in range(2*n)]
                    m=[((i*7+9)&15)|(((i*5+12)&15)<<4) for i in range(n)]
                    v=[((i*3+5)&15)|(((i*11+2)&15)<<4) for i in range(n)]
                    expected=quantized_expected(p,g,ms,vs,m,v,steps,repeat)
                    fixture=struct.pack('<II',n,repeat)+pack(p)+pack(g)+pack(ms)+pack(vs)+bytes(m)+bytes(v)
                else:
                    g=[f32((j%2*2-1)*value) for j,value in enumerate(g)]
                    m=[f32(-.12+(j%7)*.04) for j in range(n)]
                    v=[f32(.001+(j%9)*.012) for j in range(n)]
                    expected=full_expected(p,g,m,v,steps,repeat,mode=='full-step')
                    fixture=struct.pack('<II',n,repeat)+pack(p)+pack(g)+pack(m)+pack(v)
                incoming=path/'input';outgoing=path/'output';incoming.write_bytes(fixture)
                subprocess.run([str(probe),mode,str(steps),str(incoming),str(outgoing)],check=True)
                actual=outgoing.read_bytes();sizes=[2*n]*3 if mode=='quantized' else [n]*3
                offset=0
                for size,answer in zip(sizes,expected[:3]):
                    maximum=max(maximum,compare(floats(actual,offset,size),answer));values+=size;offset+=size*4
                if mode=='quantized':
                    assert list(actual[offset:offset+n])==expected[3]
                    assert list(actual[offset+n:offset+2*n])==expected[4]
                    assert all(x<16 for x in actual[offset:])
                    offset+=2*n
                assert len(actual)==offset
                records.append({'mode':mode,'n':n,'steps':steps,'repeat':repeat,'result':'pass'})
    print(json.dumps({'result':'pass','cases':records,'floating_values_checked':values,
                      'quantizer_boundary_checks':90,'max_abs_error':maximum,
                      'tolerance':'original absolute 1e-3; packed bytes exact',
                      'oracle':'Python double scalar equations and independent linear midpoint scan; no production helpers'},indent=2))
if __name__=='__main__':main()
