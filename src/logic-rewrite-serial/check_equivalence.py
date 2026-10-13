"""Independent AIGER parser and exhaustive, scalar Boolean evaluator.

No synthesis code or truth-table helpers from the port are called. Small
circuits are evaluated for every input assignment; large circuits need ABC
SAT equivalence (the documented standard validation command).
"""
import argparse
import random

def read_aig(path):
    with open(path, 'rb') as f:
        header=f.readline().split()
        assert header[0] == b'aig'
        m,i,l,o,a=map(int,header[1:6])
        assert l == 0 and m == i+a
        outputs=[int(f.readline()) for _ in range(o)]
        def varint():
            value=0;shift=0
            while True:
                byte=f.read(1)
                assert byte, 'truncated AIGER'
                v=byte[0];value |= (v&127)<<shift
                if v<128:return value
                shift+=7
        gates=[]
        for n in range(i+1,m+1):
            r0=2*n-varint();r1=r0-varint()
            assert 0 <= r1 <= r0 < 2*n
            gates.append((r0,r1))
        return i,outputs,gates

def evaluate(circuit,assignment):
    i,outs,gates=circuit
    values=[False]+[bool((assignment>>n)&1) for n in range(i)]
    def literal(lit):return values[lit//2] != bool(lit&1)
    for a,b in gates:values.append(literal(a) and literal(b))
    return tuple(literal(o) for o in outs)

def evaluate_words(circuit,input_words,samples):
    # Each bit position is an independent scalar Boolean assignment. This is
    # netlist interpretation, not cut enumeration or resynthesis.
    i,outs,gates=circuit
    mask=(1<<samples)-1
    values=[0]+input_words
    def literal(lit):
        return values[lit//2] ^ (mask if lit&1 else 0)
    for a,b in gates:values.append(literal(a)&literal(b))
    return [literal(o) for o in outs]

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('original');parser.add_argument('results',nargs='+')
    parser.add_argument('--samples',type=int,default=0)
    args=parser.parse_args()
    source=read_aig(args.original)
    if args.samples:
        assert args.samples >= 2
        rng=random.Random(0)
        words=[(rng.getrandbits(args.samples)&~3)|2 for _ in range(source[0])]
        expected=evaluate_words(source,words,args.samples)
    else:
        assert source[0] <= 12, 'use --samples or SAT-based ABC cec for large circuits'
    for path in args.results:
        result=read_aig(path)
        assert result[0] == source[0] and len(result[1]) == len(source[1])
        if args.samples:
            actual=evaluate_words(result,words,args.samples)
            assert actual == expected,(path,'Boolean output mismatch')
            print(f'PASS exact Boolean samples: {path}: {args.samples} assignments, {len(actual)} outputs, seed 0, includes all-zero/all-one')
        else:
            for assignment in range(1<<source[0]):
                assert evaluate(source,assignment)==evaluate(result,assignment),(path,assignment)
            print(f'PASS exact exhaustive Boolean equivalence: {path}: {1<<source[0]} assignments')
