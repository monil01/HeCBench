"""Independent exact oracle: hashlib SHA-256 and cryptography AES-CCM.

Test artifacts are created only in this port's private log directory. Synthetic
positive vectors are accuracy fixtures, never a replacement for make run data.
"""
import hashlib
import subprocess
from pathlib import Path
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESCCM

HERE = Path(__file__).resolve().parent
LOG = HERE.parent.parent / '.porting-state/porting_logs/bitcracker-serial/codex_20261013T194600'
LOG.mkdir(parents=True, exist_ok=True)

def patch_file(path, data):
    # Keep generated fixtures and source harness edits within apply_patch.
    patch = '*** Begin Patch\n*** Add File: ' + str(path) + '\n'
    patch += ''.join('+' + line + '\n' for line in data.splitlines())
    patch += '*** End Patch\n'
    subprocess.run(['apply_patch', patch], check=True, capture_output=True)

def key_for(password, salt):
    utf = b''.join(bytes((c, 0)) for c in password)
    initial = hashlib.sha256(hashlib.sha256(utf).digest()).digest()
    previous = bytes(32)
    for counter in range(1048576):
        previous = hashlib.sha256(previous + initial + salt + counter.to_bytes(8, 'little')).digest()
    return previous

def inspect(key, nonce, ciphertext):
    aes = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
    plain = bytearray()
    for i in range(0, 44, 16):
        stream = aes.update(bytes([2]) + nonce + (i//16+1).to_bytes(3, 'big'))
        plain.extend(a ^ b for a, b in zip(ciphertext[i:i+16], stream))
    # AESCCM independently constructs CBC-MAC, flags, padding and encrypted tag.
    sealed = AESCCM(key, tag_length=16).encrypt(nonce, bytes(plain), None)
    assert sealed[:44] == ciphertext
    return bytes(plain), sealed[44:]

def run(hashpath, dictpath, batch=2):
    result = subprocess.run([str(HERE/'main'), '-f', str(hashpath), '-d', str(dictpath),
                             '-b', str(batch), '--probe'], capture_output=True, text=True, check=True)
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith('PROBE ')]
    return result.stdout, rows

def source_harness():
    reference = HERE.parent / 'bitcracker-cuda'
    attack = (reference / 'attack.cu').read_text()
    body = attack[attack.index('__device__\nvoid encrypt'):attack.index('\nint   *h_found;')]
    prefix = '''#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define __device__
#define __constant__
#define __global__
#define __forceinline__ inline
#include "sha256.h"
#include "aes.h"
#define PSWD_NUM_UINT32 32
#define HASH_BLOCK_NUM_UINT32 64
#define NUM_HASH_BLOCKS 1048576
struct { unsigned x=0; } threadIdx, blockIdx;
struct { unsigned x=1; } blockDim, gridDim;
static uint32_t __byte_perm(uint32_t a,uint32_t,unsigned) {
 return (a>>24)|((a>>8)&0xff00)|((a<<8)&0xff0000)|(a<<24);
}
'''
    # Native execution of the actual read-only CUDA kernel body. Only qualifiers
    # and the launch indices are emulated; the computation is unchanged.
    suffix = '''
int main(int argc,char** argv) {
 if(argc!=2) return 2;
 FILE* f=fopen(argv[1],"r"); if(!f) return 3;
 auto* pre=(uint32_t*)malloc(size_t(1048576)*64*4);
 if(!pre) return 4;
 unsigned char raw[216];
 for(unsigned i=0;i<sizeof(raw);++i) { unsigned x; if(fscanf(f,"%2x",&x)!=1) return 5; raw[i]=x; }
 fclose(f);
 unsigned char salt[16],padding[40]={0x80}; padding[38]=2; padding[39]=0xc0;
 memcpy(salt,raw,16); kernel_w_block(salt,padding,pre);
 unsigned char nonce[12],mac[16],vmk[44],v[16]={2},m[16]={2},b[16]={0x3a};
 uint32_t password[32];
 memcpy(nonce,raw+16,12); memcpy(mac,raw+28,16); memcpy(vmk,raw+44,44);
 for(int i=0;i<32;++i) { const unsigned char* p=raw+88+4*i; password[i]=uint32_t(p[0])<<24|uint32_t(p[1])<<16|uint32_t(p[2])<<8|p[3]; }
 memcpy(v+1,nonce,12); v[15]=1; memcpy(m+1,nonce,12); memcpy(b+1,nonce,12); b[15]=44;
 int found=-1;
 decrypt_vmk_with_mac(1,&found,vmk,v,mac,m,b,pre[0],pre[1],pre[2],pre[3],0,0,0,0,password,pre);
 printf("SOURCE_MATCH %d\\n",found==0); free(pre); return 0;
}
'''
    path = LOG/'cuda_kernel_host.cpp'
    wsource = (reference/'w_blocks.cu').read_text()
    wbody = wsource[wsource.index('#define ROR'):wsource.index('\nint evaluate_w_block')]
    prefix += '#define SALT_SIZE 16\n#define PADDING_SIZE 40\n'
    patch_file(path, prefix + wbody + body + suffix)
    subprocess.run(['g++', '-std=c++17', '-O3', '-I'+str(reference), str(path),
                    '-o', str(LOG/'cuda_kernel_host')], check=True)

def main():
    standard = HERE.parent/'bitcracker-cuda/hash_pass'
    hashpath = standard/'img_win8_user_hash.txt'
    fields = hashpath.read_text().strip().split('$')
    salt, nonce, body = bytes.fromhex(fields[4]), bytes.fromhex(fields[7]), bytes.fromhex(fields[9])
    candidates = (standard/'user_passwords_60000.txt').read_bytes().splitlines()[:3]
    patch_file(LOG/'real_smoke.txt', b'\n'.join(candidates).decode()+'\n')
    stdout, rows = run(hashpath, LOG/'real_smoke.txt')
    patch_file(LOG/'real_smoke.stdout',stdout)
    assert len(rows) == 3 and 'Total passwords evaluated: 3' in stdout
    for password, row in zip(candidates, rows):
        key = key_for(password,salt); plain, tag = inspect(key,nonce,body[16:])
        assert row[2:] == [key.hex(),plain.hex(),tag.hex(),str(int(tag==body[:16]))], row
        print('EXACT real candidate', password.decode(), key.hex(), 'match', tag==body[:16], flush=True)
    source_harness()
    wrongkey=key_for(b'WrongPass',salt)
    # Exercise both SHA password block paths, minimum/maximum accepted lengths,
    # positive authentication, all three VMK blocks, and the first-match index.
    for length in (8,27,28,55):
        password = b'P' * length; key = key_for(password,salt)
        plain = bytes(range(44)); sealed = AESCCM(key,tag_length=16).encrypt(nonce,plain,None)
        line = '$bitlocker$0$16$'+salt.hex()+'$1048576$12$'+nonce.hex()+'$60$'+(sealed[-16:]+sealed[:-16]).hex()+'\n'
        hp, dp = LOG/f'positive_{length}.hash', LOG/f'positive_{length}.txt'
        patch_file(hp,line); patch_file(dp,'short\nWrongPass\n'+password.decode()+'\n')
        stdout, rows = run(hp,dp,2)
        patch_file(LOG/f'positive_{length}.stdout',stdout)
        wrongplain,wrongtag=inspect(wrongkey,nonce,sealed[:-16])
        wrongrow=[wrongkey.hex(),wrongplain.hex(),wrongtag.hex(),'0']
        correctrow=[key.hex(),plain.hex(),sealed[-16:].hex(),'1']
        assert len(rows)==2 and rows[0][2:]==wrongrow and rows[1][2:]==correctrow
        assert 'Password found: '+password.decode() in stdout
        assert 'Total passwords evaluated: 2' in stdout
        # Invalidate one MAC bit; must exhaust dictionary and report no match.
        broken = bytearray(sealed[-16:]); broken[0]^=1
        bad = LOG/f'negative_{length}.hash'
        patch_file(bad,line.replace((sealed[-16:]+sealed[:-16]).hex(),(broken+sealed[:-16]).hex()))
        stdout, rows = run(bad,dp,1)
        patch_file(LOG/f'negative_{length}.stdout',stdout)
        assert rows[0][2:]==wrongrow and rows[1][2:]==correctrow[:-1]+['0']
        assert 'Password not found!' in stdout
        assert 'Iter: 2, num passwords read: 1' in stdout
        padded = bytearray(128)
        utf = b''.join(bytes((c,0)) for c in password)
        padded[:len(utf)] = utf; padded[len(utf)] = 0x80
        end = 64 if length<=27 else 128
        padded[end-8:end] = (len(utf)*8).to_bytes(8,'big')
        if length<=27: padded[56:60]=bytes([255])*4
        for expected, mac in ((1,sealed[-16:]),(0,broken)):
            fp=LOG/f'source_{length}_{expected}.txt'
            patch_file(fp,(salt+nonce+mac+sealed[:-16]+padded).hex()+'\n')
            result=subprocess.run([str(LOG/'cuda_kernel_host'),str(fp)],check=True,capture_output=True,text=True)
            assert result.stdout.strip()=='SOURCE_MATCH '+str(expected), result.stdout
        print('EXACT positive and corrupted-MAC negative length',length,flush=True)
    print('PASS 19 independent exact SHA-256 keys, AES-CCM plaintexts, tags, and match outcomes; 8 native CUDA-body checks',flush=True)

if __name__ == '__main__':
    main()
