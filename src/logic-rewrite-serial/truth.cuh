#include "serial_ops.h"
#pragma once
#include "common.h"

namespace Aig {

 void getElemTruthTable(unsigned * vTruthElem, int nVars);

 inline
void cutTruthIter(int nodeId, const int * pFanin0, const int * pFanin1, 
                  unsigned * vTruthMem, int * visited, int * pVisitedSize, int nWords) {
    int fanin0Id, fanin1Id, fanin0TruthIdx, fanin1TruthIdx;
    int lit0, lit1;

    fanin0Id = dUtils::AigNodeID(pFanin0[nodeId]);
    fanin1Id = dUtils::AigNodeID(pFanin1[nodeId]);
    fanin0TruthIdx = fanin1TruthIdx = -1;
    for (int j = 0; j < *pVisitedSize; j++)
        if (visited[j] == fanin0Id) {
            fanin0TruthIdx = j;
            break;
        }
    for (int j = 0; j < *pVisitedSize; j++)
        if (visited[j] == fanin1Id) {
            fanin1TruthIdx = j;
            break;
        }
    assert(fanin0TruthIdx != -1 && fanin1TruthIdx != -1);

    lit0 = pFanin0[nodeId], lit1 = pFanin1[nodeId];
    if (!dUtils::AigNodeIsComplement(lit0) && !dUtils::AigNodeIsComplement(lit1))
        for (int i = 0; i < nWords; i++)
            vTruthMem[(*pVisitedSize) * nWords + i] = 
                vTruthMem[fanin0TruthIdx * nWords + i] & vTruthMem[fanin1TruthIdx * nWords + i];
    else if (!dUtils::AigNodeIsComplement(lit0) && dUtils::AigNodeIsComplement(lit1))
        for (int i = 0; i < nWords; i++)
            vTruthMem[(*pVisitedSize) * nWords + i] = 
                vTruthMem[fanin0TruthIdx * nWords + i] & ~vTruthMem[fanin1TruthIdx * nWords + i];
    else if (dUtils::AigNodeIsComplement(lit0) && !dUtils::AigNodeIsComplement(lit1))
        for (int i = 0; i < nWords; i++)
            vTruthMem[(*pVisitedSize) * nWords + i] = 
                ~vTruthMem[fanin0TruthIdx * nWords + i] & vTruthMem[fanin1TruthIdx * nWords + i];
    else
        for (int i = 0; i < nWords; i++)
            vTruthMem[(*pVisitedSize) * nWords + i] = 
                ~vTruthMem[fanin0TruthIdx * nWords + i] & ~vTruthMem[fanin1TruthIdx * nWords + i];

    visited[(*pVisitedSize)++] = nodeId;
}








template <int STACK_SIZE>
 inline
void getCutTruthTableSingle(const int * pFanin0, const int * pFanin1, 
                            unsigned * pTruth, const unsigned * vTruthElem, 
                            const int * pCut, int nVars, int rootId, int nMaxCutSize, int nPIs,
                            unsigned * vTruthMem = NULL, const int * vNumSaved = NULL) {
    int nodeId;
    int fVisited, fAllocated, nWords, nWordsElem, nIntNodes;
    int stack[STACK_SIZE], stackRes[STACK_SIZE], visited[STACK_SIZE];
    int stackTop, stackResTop, visitedSize;

    nWords = dUtils::TruthWordNum(nVars);
    nWordsElem = dUtils::TruthWordNum(nMaxCutSize);

    visitedSize = 0;
    for (int i = 0; i < nVars; i++) {
        visited[visitedSize++] = pCut[i];
    }

    
    stackTop = stackResTop = -1;
    stack[++stackTop] = rootId;
    while (stackTop != -1) {
        
        nodeId = stack[stackTop--];
        fVisited = 0;
        for (int i = 0; i < visitedSize; i++) {
            if (visited[i] == nodeId) {
                fVisited = 1;
                break;
            }
        }
        if (fVisited) continue;

        assert(dUtils::AigIsNode(nodeId, nPIs));
        assert(visitedSize < STACK_SIZE);
        visited[visitedSize++] = nodeId;

        
        int j = stackResTop++;
        for (; j >= 0 && stackRes[j] < nodeId; j--) 
            stackRes[j + 1] = stackRes[j];
        stackRes[j + 1] = nodeId;

        
        assert(stackTop < STACK_SIZE - 2);
        stack[++stackTop] = dUtils::AigNodeID(pFanin1[nodeId]);
        stack[++stackTop] = dUtils::AigNodeID(pFanin0[nodeId]);
    }
    nIntNodes = stackResTop + 1;
    assert(stackRes[0] == rootId);
    
    if (vNumSaved != NULL)
        assert(nIntNodes >= vNumSaved[rootId] && nIntNodes + nVars < STACK_SIZE);
    else
        assert(nIntNodes + nVars < STACK_SIZE);
    
    
    
    if (vTruthMem == NULL) {
        vTruthMem = (unsigned *) malloc((nVars + nIntNodes) * nWords * sizeof(unsigned));
        assert(vTruthMem != NULL); 
        fAllocated = 1;
    } else
        fAllocated = 0;
    
    visitedSize = 0;
    
    for (int i = 0; i < nVars; i++) {
        for (int j = 0; j < nWords; j++)
            vTruthMem[i * nWords + j] = vTruthElem[i * nWordsElem + j];
        visited[visitedSize++] = pCut[i];
    }
    for (int i = stackResTop; i >= 0; i--) {
        cutTruthIter(stackRes[i], pFanin0, pFanin1, vTruthMem, visited, &visitedSize, nWords);
    }
    assert(visited[visitedSize - 1] == rootId);

    
    for (int i = 0; i < nWords; i++)
        pTruth[i] = vTruthMem[(visitedSize - 1) * nWords + i];
    
    if (fAllocated)
        free(vTruthMem);
}





template <int CUT_TABLE_NUM_COLS, int STACK_SIZE>
 void getCutTruthTable(const int * pFanin0, const int * pFanin1, const int * vNumSaved,
                                 const int * vIndices, const int * vCutTable, const int * vCutSizes, 
                                 unsigned * vTruth, const int * vTruthRanges, const unsigned * vTruthElem,
                                 int nIndices, int nPIs, int nMaxCutSize) {
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int rootId, nVars;
    int startIdx;

    for (; idx < nIndices; idx += nThreads) {
        rootId = vIndices[idx];
        nVars = vCutSizes[rootId];
        startIdx = (idx == 0 ? 0 : vTruthRanges[idx - 1]);
        getCutTruthTableSingle<STACK_SIZE>(pFanin0, pFanin1, vTruth + startIdx, vTruthElem,
                                           vCutTable + rootId * CUT_TABLE_NUM_COLS, nVars,
                                           rootId, nMaxCutSize, nPIs, NULL, vNumSaved);
    }
}







template <int STACK_SIZE>
 void getCutTruthTableConsecutive(const int * pFanin0, const int * pFanin1, const int * vNumSaved,
                                            const int * vIndices, const int * vCuts, const int * vCutRanges,
                                            unsigned * vTruth, const int * vTruthRanges, const unsigned * vTruthElem,
                                            int nIndices, int nPIs, int nMaxCutSize, int * vNode2ConeResynIdx = NULL) {
    int idx = workBlock.x * workWidth.x + workItem.x;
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
} 
