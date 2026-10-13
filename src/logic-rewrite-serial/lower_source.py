"""Reproducible mechanical lowering; never modifies the reference directory.

All generated text is installed with apply_patch. Cooperative truth storage and
paired polarity evaluation are separately lowered, rather than emulated.
"""
import pathlib
import re
import subprocess

root = pathlib.Path(__file__).resolve().parent
source = root.parent / 'logic-rewrite-cuda'
def install(path, text):
    if path.exists() and path.read_text() == text:
        return
    if path.exists():
        patch = '*** Begin Patch\n*** Delete File: '+str(path)+'\n*** End Patch\n'
        subprocess.run(['apply_patch'], input=patch, text=True, check=True, stdout=subprocess.DEVNULL)
    patch='*** Begin Patch\n*** Add File: '+str(path)+'\n'+''.join('+'+l+'\n' for l in text.splitlines())+'*** End Patch\n'
    subprocess.run(['apply_patch'],input=patch,text=True,check=True,stdout=subprocess.DEVNULL)

for p in source.iterdir():
    if p.suffix not in ('.cu','.h','.cuh','.inc') or p.name=='CLI11.hpp': continue
    text=p.read_text()
    if p.name == 'robin_hood.h':
        install(root/p.name,text)
        continue
    if p.name=='main.cu':
        text=re.sub(r'#include "cli/[^\n]+\n','',text)
        start=text.index('void runInteractive(')
        end=text.index('\nint main(',start)
        text=text[:start]+'''void runInteractive(CmdMan & cmdman, AIGMan & aigman) {
    std::string command;
    while (std::cout << "gpuls> " && std::getline(std::cin, command)) {
        if (command == "exit" || command == "quit") break;
        launchCmd(cmdman, aigman, command);
    }
    std::cout << "gpuls terminated.\\nterminating ...\\n";
}
'''+text[end:]
    if p.name=='command_manager.h':
        text=text.replace('#include "cli/cli.h"','')
        text=re.sub(r'    void cliMenuAddCommands[^\n]+\n','',text)
    if p.name=='command_manager.cu':
        text=text[:text.index('void CmdMan::cliMenuAddCommands')]
    text=re.sub(r'^\s*#include\s*[<"](?:thrust/|cub/|cuda)[^\n]+\n','',text,flags=re.M)
    if p.name=='common.h':
        text=text[:text.index('// error checking helpers')]
        text+='\n#define gpuErrchk(ans) checkStatus(ans)\n#define gpuChkStackOverflow(ans) checkStatus(ans)\n#define cdpErrchk(ans) checkStatus(ans)\n'
    if p.name=='rewrite.cu':
        text=text.replace('free(mapping);', 'delete [] mapping;')
        start=text.index('void ShowMemory() {')
        end=text.index('\n}',start)+2
        text=text[:start]+'void ShowMemory() {}'+text[end:]
        text=text.replace('if(id <= n) {\n        fanin[id] <<= 1;',
                          'if(id < n) {\n        fanin[id] <<= 1;')
        text=text.replace('void CPUSolver::Reorder() {','''void CPUSolver::Reorder() {
    // Node zero is the false constant in the rewrite manager. It is not
    // counted or permuted with primary inputs, but must have a valid mapping.
    order[0] = 0;
    level[0] = 0;
    for (int i = 0; i <= numInputs; ++i) {
        phase[i] = 0;
        isDeleted[i] = 0;
        fanin0[i] = fanin1[i] = 0;
    }''')
    if p.name=='truth.cuh':
        start=text.index('    typedef cub::WarpScan<int> WarpScan;')
        text=text[:start]+'''    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nIndices) return;
    int cutStart = idx == 0 ? 0 : vCutRanges[idx-1];
    int nVars = vCutRanges[idx] - cutStart;
    int truthStart = idx == 0 ? 0 : vTruthRanges[idx-1];
    getCutTruthTableSingle<STACK_SIZE>(pFanin0, pFanin1, vTruth+truthStart,
        vTruthElem, vCuts+cutStart, nVars, vIndices[idx], nMaxCutSize,
        nPIs, NULL, vNumSaved);
    if (vNode2ConeResynIdx) {
        std::vector<int> pending{vIndices[idx]};
        std::vector<int> seen;
        while (!pending.empty()) {
            int node = pending.back(); pending.pop_back();
            if (std::find(vCuts+cutStart,vCuts+vCutRanges[idx],node) != vCuts+vCutRanges[idx]) continue;
            if (std::find(seen.begin(),seen.end(),node) != seen.end()) continue;
            seen.push_back(node);
            if (node != vIndices[idx]) vNode2ConeResynIdx[node] = idx;
            pending.push_back(dUtils::AigNodeID(pFanin0[node]));
            pending.push_back(dUtils::AigNodeID(pFanin1[node]));
        }
    }
}
} // namespace Aig
'''
    if p.name=='refactor_mffc.cu':
        text=text.replace('nOtherAdded = __shfl_xor_sync(warpMask, nAdded, 1);', '''nOtherAdded = evalSubgNumAdded(
            rootId, &nOtherNewLevel, vCuts + startIdx, nVars, nSaved,
            1000000000, pLevels, vNode2ConeResynIdx, htKeys, htValues,
            htCapacity, vSubgTable, vSubgLinks, vSubgLens, idx ^ 1);''')
        text=text.replace('nOtherNewLevel = __shfl_xor_sync(warpMask, nNewLevel, 1);','// paired polarity level computed above')
        text=text.replace('warpMask = __activemask();','warpMask = 0;')
    if p.name=='refactor.cu':
        text=text.replace('assert(nNewObjs - nNodes > 0);', '''int nOldEntries = std::lower_bound(vReconstructedIds,
        vReconstructedIds + nNewObjs, static_cast<uint32>(nObjs)) - vReconstructedIds;''')
        text=text.replace('NUM_BLOCKS(nNewObjs - nNodes,','NUM_BLOCKS(nNewObjs - nOldEntries,')
        text=text.replace('vReconstructedKeys + nNodes, vReconstructedIds + nNodes,','vReconstructedKeys + nOldEntries, vReconstructedIds + nOldEntries,')
        text=text.replace('nNewObjs - nNodes, nObjs, nBufferLen','nNewObjs - nOldEntries, nObjs, nBufferLen')
        text=re.sub(r'    size_t cuStackSize = 0;.*?(?=    int nObjsNew,)', '',text,flags=re.S)
        text=text.replace('cudaDeviceSetLimit(cudaLimitStackSize, cuStackSize);','')
    # Strip comments before recognizing launches so commented experiments stay inert.
    text=re.sub(r'/\*.*?\*/|//[^\n]*',lambda m:'\n'*m.group().count('\n'),text,flags=re.S)
    text=re.sub(r'([\w:]+(?:<[^;{}\n]+?>)?)\s*<<<(.*?)>>>\s*\((.*?)\);',
        lambda m:'launch('+m[2]+', [&] { '+m[1]+'('+m[3]+'); });',text,flags=re.S)
    text=re.sub(r'\b__(?:host|device|global|managed|constant)__\b','',text)
    text=text.replace('__forceinline__','inline').replace('__syncthreads();','').replace('__threadfence();','')
    for a,b in [('thrust::','serial::'),('blockIdx','workBlock'),('threadIdx','workItem'),('blockDim','workWidth'),('gridDim','workGroups'),('atomicAdd','sequentialAdd'),('atomicSub','sequentialSub'),('atomicCAS','sequentialCAS'),('cudaMalloc','hostAlloc'),('cudaHostAlloc','hostPinnedAlloc'),('cudaFreeHost','hostFree'),('cudaFree','hostFree'),('cudaMemcpy','hostCopy'),('cudaMemset','hostSet'),('cudaDeviceSynchronize','hostSynchronize'),('cudaPeekAtLastError','hostLastError'),('cudaGetLastError','hostLastError'),('cudaGetErrorString','hostError'),('cudaDeviceReset','hostReset'),('cudaDeviceGetLimit','hostLimitGet'),('cudaDeviceSetLimit','hostLimitSet'),('cudaError_t','int'),('cudaSuccess','0'),('cudaStackSize','hostStackSize'),('GPUSolver','SerialSolver'),('GPU','Serial')]:
        text=text.replace(a,b)
    text=re.sub(r'(?:cuda(?:Memcpy\w+|Limit\w+|HostAllocDefault)|hostCopy(?:DeviceToDevice|DeviceToHost|HostToDevice)|hostPinnedAllocDefault)','0',text)
    # CPU-specific stack/heap diagnostics have no meaning in a host implementation.
    text=re.sub(r'^\s*printf\("(?:SerialSolver: setting|>> Dynamic heap)[^;]+;','',text,flags=re.M)
    text='#include "serial_ops.h"\n'+text
    install(root/(p.stem+'.cpp' if p.suffix=='.cu' else p.name),text)
