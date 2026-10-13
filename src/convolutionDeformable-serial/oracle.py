#!/usr/bin/env python3
"""Independent double precision grid_sample/Conv2d autograd verification.

PyTorch is only a verification dependency. The native binary has no libraries.
Fixtures are separate tests, never replacements for the standard workload.
"""
import pathlib
import subprocess
import tempfile
import types
import sys
import runpy
import re
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.manual_seed(41)


def read_dump(path):
    data = {}
    for line in path.read_text().splitlines():
        words = line.split()
        values = np.array([float(x) for x in words[2:]])
        assert len(values) == int(words[1]), words[0]
        data[words[0]] = values
    return data


def compare(name, actual, expected):
    a = np.asarray(actual).reshape(-1)
    e = np.asarray(expected).reshape(-1)
    assert a.shape == e.shape, (name, a.shape, e.shape)
    assert np.isfinite(a).all() and np.isfinite(e).all(), name
    diff = np.abs(a-e)
    tolerance = 1e-3*np.maximum(1, np.abs(e))
    assert np.all(diff <= tolerance), (name, float(diff.max()), int(np.argmax(diff/tolerance)))
    print(f'{name}: PASS elements={len(a)} max_abs={diff.max():.9g} max_tolerance_ratio={(diff/tolerance).max():.9g}')


def reference(shape, inputs):
    n,c,o,h,w,kh,kw,sh,sw,ph,pw,dh,dw,g = shape
    oh = (h+2*ph-dh*(kh-1)-1)//sh+1
    ow = (w+2*pw-dw*(kw-1)-1)//sw+1
    k = kh*kw
    tensors = []
    for data, size in zip(inputs, [(n,c,h,w),(o,c,kh,kw),(o,),
                                  (3*g*k,c,kh,kw),(3*g*k,),(n,o,oh,ow)]):
        tensors.append(torch.tensor(data, dtype=torch.double).reshape(size).requires_grad_())
    x, weight, bias, pweight, pbias, target = tensors
    pred = F.conv2d(x, pweight, pbias, stride=(sh,sw), padding=(ph,pw), dilation=(dh,dw))
    offset = pred[:, :2*g*k]
    mask = pred[:, 2*g*k:].sigmoid()
    offset.retain_grad()
    mask.retain_grad()
    yy,xx = torch.meshgrid(torch.arange(oh,dtype=torch.double)*sh-ph,
                           torch.arange(ow,dtype=torch.double)*sw-pw,indexing='ij')
    pieces = []
    for channel in range(c):
        group = channel//(c//g)
        for ky in range(kh):
            for kx in range(kw):
                kk = ky*kw+kx
                y = yy+ky*dh+offset[:,2*(group*k+kk)]
                z = xx+kx*dw+offset[:,2*(group*k+kk)+1]
                grid = torch.stack((2*z/(w-1)-1, 2*y/(h-1)-1),dim=-1)
                sampled = F.grid_sample(x[:,channel:channel+1], grid, mode='bilinear',
                                        padding_mode='zeros',align_corners=True)[:,0]
                # CUDA uses an open interval and defines derivatives zero outside.
                sampled = sampled*((y>-1)&(z>-1)&(y<h)&(z<w))
                pieces.append(sampled*mask[:,group*k+kk])
    columns = torch.stack(pieces,dim=1).reshape(n,c*k,oh*ow)
    output = torch.matmul(weight.reshape(o,c*k),columns).reshape(n,o,oh,ow)+bias[None,:,None,None]
    loss = (target-output).mean()
    loss.backward()
    return {'y': output.detach().numpy(), 'loss': loss.detach().numpy(),
            'dx': x.grad.numpy(), 'dw': weight.grad.numpy(), 'db': bias.grad.numpy(),
            'dpw': pweight.grad.numpy(), 'dpb': pbias.grad.numpy(),
            'doffset': offset.grad.numpy(), 'dmask': mask.grad.numpy(),
            'offset': offset.detach().numpy(), 'mask': mask.detach().numpy()}


def check_case(name, shape, inputs, tmp):
    fixture = tmp/f'{name}.txt'
    dump = tmp/f'{name}.out'
    with fixture.open('w') as f:
        f.write(' '.join(map(str,shape))+'\n')
        for x in inputs:
            f.write(' '.join(format(float(v),'.9g') for v in np.asarray(x,dtype=np.float32).reshape(-1))+'\n')
    subprocess.run([str(ROOT/'main'),'--fixture',str(fixture),'--dump',str(dump)],check=True)
    actual = read_dump(dump)
    expected = reference(shape,[np.asarray(x,dtype=np.float32) for x in inputs])
    for field in expected:
        compare(f'{name}/{field}',actual[field],expected[field])
    # Prevent weak cases whose gradients would hide omitted stages at tolerance.
    for field in ('dx','dw','doffset','dmask','dpw','dpb'):
        assert np.max(np.abs(expected[field])) > 1e-3, (name, field, 'vacuous oracle')


def philox(subsequence, counter):
    # Independent tuple implementation, with the Random123 zero-key known answer.
    mask = (1<<32)-1
    ctr = (counter & mask,counter>>32,subsequence & mask,subsequence>>32)
    key = (0,0)
    for _ in range(10):
        a = ctr[0]*0xD2511F53
        b = ctr[2]*0xCD9E8D57
        ctr = ((b>>32)^ctr[1]^key[0],b & mask,(a>>32)^ctr[3]^key[1],a & mask)
        key = ((key[0]+0x9E3779B9)&mask,(key[1]+0xBB67AE85)&mask)
    return ctr


def seeded(tmp):
    dump = tmp/'seeded.out'
    subprocess.run([str(ROOT/'main'),'--smoke','--dump',str(dump)],check=True)
    a = read_dump(dump)
    # Execute the original class's initialization on CPU, stubbing only its unused
    # CUDA extension import. No files or existing reference artifacts are written.
    sys.modules['_ext'] = types.SimpleNamespace()
    source = ROOT.parent/'convolutionDeformable-cuda'/'dcn_v2.py'
    cls = runpy.run_path(str(source))['DCN']
    torch.manual_seed(0)
    x = torch.randn(10,4,5,6)
    dcn = cls(4,4,(3,3),1,1,deformable_groups=2)
    for name, expected in [('x',x),('w',dcn.weight),('b',dcn.bias),
                           ('pw',dcn.conv_offset_mask.weight),('pb',dcn.conv_offset_mask.bias)]:
        compare('seeded/'+name,a[name],expected.detach().numpy())
    assert philox(0,0) == (0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8)
    target = []
    for i in range(len(a['target'])):
        word = philox(i,0)[0]
        u = np.float32(np.float32(word)*np.float32(2**-32)+np.float32(2**-33))
        v = np.float32(float(u)*float(np.float32(.02))+float(np.float32(-.01)))
        target.append(np.float32(-.01) if v == np.float32(.01) else v)
    compare('seeded/target',a['target'],target)
    assert np.array_equal(a['target'].astype(np.float32),np.asarray(target)), 'Philox differs'
    compare('seeded/y',a['y'],reference([10,4,4,5,6,3,3,1,1,1,1,1,1,2],
                                      [a[x] for x in ('x','w','b','pw','pb','target')])['y'])
    # Force a capped grid so all four lanes and subsequent Philox counters occur.
    subprocess.run([str(ROOT/'main'),'--smoke','--cuda-threads','256','--dump',str(dump)],check=True)
    a = read_dump(dump)
    target = []
    for i in range(len(a['target'])):
        word = philox(i%256,i//1024)[(i//256)%4]
        u = np.float32(np.float32(word)*np.float32(2**-32)+np.float32(2**-33))
        v = np.float32(float(u)*float(np.float32(.02))+float(np.float32(-.01)))
        target.append(np.float32(-.01) if v == np.float32(.01) else v)
    compare('seeded/capped_target',a['target'],target)
    assert np.array_equal(a['target'].astype(np.float32),np.asarray(target)), 'capped Philox differs'


def main():
    with tempfile.TemporaryDirectory(prefix='dcn-oracle-') as path:
        tmp = pathlib.Path(path)
        seeded(tmp)
        # Nonzero predictor weights exercise its input gradient; multiple groups,
        # non-square shapes, stride/dilation, bias, and fractional/outside offsets.
        for name,shape in [('fractional',[2,4,3,5,6,3,3,1,1,1,1,1,1,2]),
                           ('stride_dilation',[1,4,3,7,8,2,3,2,1,1,1,2,1,2]),
                           ('zero_offset',[2,4,3,5,6,3,3,1,1,1,1,1,1,2])]:
            n,c,o,h,w,kh,kw,sh,sw,ph,pw,dh,dw,g = shape
            oh=(h+2*ph-dh*(kh-1)-1)//sh+1
            ow=(w+2*pw-dw*(kw-1)-1)//sw+1
            rng=np.random.default_rng(123)
            x=rng.normal(0,2,(n,c,h,w)).astype('f')
            weight=rng.normal(0,1,(o,c,kh,kw)).astype('f')
            bias=rng.normal(size=o).astype('f')
            pweight=rng.normal(0,.06,(3*g*kh*kw,c,kh,kw)).astype('f')
            pbias=rng.uniform(-1.3,1.3,3*g*kh*kw).astype('f')
            if name=='zero_offset':
                pweight[:2*g*kh*kw]=0
                pbias[:2*g*kh*kw]=0
            target=rng.uniform(-.01,.01,(n,o,oh,ow)).astype('f')
            check_case(name,shape,[x,weight,bias,pweight,pbias,target],tmp)
    print('Independent oracle: PASS')


def standard(log):
    """Full original-size loss oracle; independent source RNG and regular conv.

    Zero initialized offset/mask predictor makes the forward operation exactly
    half a zero-padded ordinary convolution. Gradients are checked separately by
    the autograd cases and native direct gather samples.
    """
    sys.modules['_ext'] = types.SimpleNamespace()
    cls = runpy.run_path(str(ROOT.parent/'convolutionDeformable-cuda'/'dcn_v2.py'))['DCN']
    torch.manual_seed(0)
    x = torch.randn(100,64,128,128)
    model = cls(64,64,(3,3),1,1,deformable_groups=2)
    total = 0.0
    threads = 261120
    mask = np.uint64((1<<32)-1)
    for batch in range(100):
        first=batch*64*128*128
        index=np.arange(first,first+64*128*128,dtype=np.uint64)
        counter=index//(4*threads)
        subsequence=index%threads
        ctr=[counter & mask,counter>>32,subsequence & mask,subsequence>>32]
        key0=0
        key1=0
        for _ in range(10):
            a=ctr[0]*np.uint64(0xD2511F53)
            b=ctr[2]*np.uint64(0xCD9E8D57)
            ctr=[(b>>32)^ctr[1]^np.uint64(key0),b & mask,
                 (a>>32)^ctr[3]^np.uint64(key1),a & mask]
            key0=(key0+0x9E3779B9)&int(mask)
            key1=(key1+0xBB67AE85)&int(mask)
        lane=(index//threads)%4
        word=np.choose(lane.astype('i'),ctr)
        u=word.astype('f')*np.float32(2**-32)+np.float32(2**-33)
        target=(u.astype('d')*float(np.float32(.02))+float(np.float32(-.01))).astype('f')
        target[target==np.float32(.01)]=np.float32(-.01)
        with torch.no_grad():
            y=F.conv2d(x[batch:batch+1],model.weight,model.bias,padding=1)*.5
        total+=np.sum(target-y.numpy().reshape(-1),dtype=np.float64)
    expected=total/x.numel()
    text=pathlib.Path(log).read_text()
    actual=float(re.search(r'Mean error: ([^\s]+)',text)[1])
    compare('standard/mean_error',[actual],[expected])
    print(f'Standard source initialization CPU oracle mean: {expected:.12g}')
    print('Standard loss oracle: PASS (104857600 output elements reduced)')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--standard-log':
        standard(sys.argv[2])
    else:
        main()
