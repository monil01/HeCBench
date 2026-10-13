#include "serial_ops.h"
#include "refactor.h"
#include "hash_table.h"
#include "vectors.cuh"
#include "truth_utils.cuh"
#include "minato_isop.cuh"
#include "alg_factor.cuh"

using namespace sop;



 int evaluateSubg(int rootId, int * pNewRootLevel, const int * vCuts, int nVars, int nNodeMax, int nLevelMax, const int * pLevels, 
                            const uint64 * htKeys, const uint32 * htValues, int htCapacity, 
                            const subgUtil::Subg<SUBG_CAP> * subg) {
    int i, counter, temp;
    int lit0, lit1, id0, id1, func0, func1, currId, fCompRoot;
    uint64 key;
    uint32 retrId;
    int vFuncs[SUBG_CAP], vLevels[SUBG_CAP];

    
    if (subg->nSize == nVars + 1) {
        subgUtil::unbindAndNodeKeyFlag(subg->pArray[nVars], &lit0, &lit1, &fCompRoot);
        if (lit0 == lit1)
            return 0;
    }
    
    for (i = 0; i < nVars; i++) {
        vFuncs[i] = vCuts[i];
        vLevels[i] = pLevels[vCuts[i]];
    }
    
    counter = 0;
    for (i = nVars; i < subg->nSize; i++) {
        subgUtil::unbindAndNodeKeyFlag(subg->pArray[i], &lit0, &lit1, &fCompRoot);
        assert(lit0 < lit1);
        id0 = dUtils::AigNodeID(lit0), id1 = dUtils::AigNodeID(lit1);
        assert(id0 < i && id1 < i);

        func0 = vFuncs[id0], func1 = vFuncs[id1]; 
        if (func0 != -1 && func1 != -1) {
            
            func0 = dUtils::AigNodeLitCond(func0, dUtils::AigNodeIsComplement(lit0));
            func1 = dUtils::AigNodeLitCond(func1, dUtils::AigNodeIsComplement(lit1));
            if (func0 > func1)
                temp = func0, func0 = func1, func1 = temp;
            key = formAndNodeKey(func0, func1);
            retrId = retrieve_single<uint64, uint32>(htKeys, htValues, key, htCapacity);
            if (retrId == rootId)
                return -1;
            
            if (retrId == (HASHTABLE_EMPTY_VALUE<uint64, uint32>))
                currId = -1;
            else
                currId = (int)retrId;
        } else
            currId = -1;
        
        
        if (currId == -1) {
            if (++counter > nNodeMax)
                return -1;
        }
        
        vLevels[i] = 1 + max(vLevels[id0], vLevels[id1]);
        if (vLevels[i] > nLevelMax)
            return -1;
        
        vFuncs[i] = currId;
    }
    *pNewRootLevel = vLevels[subg->nSize - 1];
    return counter;
}



 void getSubgTruth(subgUtil::Subg<SUBG_CAP> * subg, const int * vCuts, int nVars, unsigned * vTruth, 
                             const unsigned * vTruthElem, int nMaxCutSize) {
    int nWords = dUtils::TruthWordNum(nVars);
    int nWordsElem = dUtils::TruthWordNum(nMaxCutSize);
    int nIntNodes = subg->nSize - nVars;
    int lit0, lit1, fCompRoot;
    int fanin0Id, fanin1Id;

    unsigned * vTruthMem = (unsigned *) malloc(subg->nSize * nWords * sizeof(unsigned));

    
    for (int i = 0; i < nVars; i++) {
        for (int j = 0; j < nWords; j++)
            vTruthMem[i * nWords + j] = vTruthElem[i * nWordsElem + j];
    }

    if (nIntNodes == 1) {
        subgUtil::unbindAndNodeKeyFlag(subg->pArray[subg->nSize - 1], &lit0, &lit1, &fCompRoot);
        if (lit0 == lit1) {
            assert(fCompRoot == dUtils::AigNodeIsComplement(lit0));
            fanin0Id = dUtils::AigNodeID(lit0);
            int cutIdx = 0;
            while (cutIdx < nVars && vCuts[cutIdx] != fanin0Id) cutIdx++;
            if (cutIdx == nVars) {
                assert(fanin0Id == 0);
                if (lit0 == dUtils::AigConst0)
                    truthUtil::clear(vTruth, nVars);
                else
                    truthUtil::fill(vTruth, nVars);
                return;
            }
            assert(cutIdx < nVars);

            for (int j = 0; j < nWords; j++)
                vTruth[j] = vTruthMem[cutIdx * nWords + j];
            if (fCompRoot)
                truthUtil::truthNot(vTruth, vTruth, nVars);
            return;
        }
    }

    for (int i = nVars; i < subg->nSize; i++) {
        subgUtil::unbindAndNodeKeyFlag(subg->pArray[i], &lit0, &lit1, &fCompRoot);
        fanin0Id = dUtils::AigNodeID(lit0), fanin1Id = dUtils::AigNodeID(lit1);
        assert(fanin0Id < i && fanin1Id < i);

        if (!dUtils::AigNodeIsComplement(lit0) && !dUtils::AigNodeIsComplement(lit1))
            for (int j = 0; j < nWords; j++)
                vTruthMem[i * nWords + j] = vTruthMem[fanin0Id * nWords + j] & vTruthMem[fanin1Id * nWords + j];
        else if (!dUtils::AigNodeIsComplement(lit0) && dUtils::AigNodeIsComplement(lit1))
            for (int j = 0; j < nWords; j++)
                vTruthMem[i * nWords + j] = vTruthMem[fanin0Id * nWords + j] & ~vTruthMem[fanin1Id * nWords + j];
        else if (dUtils::AigNodeIsComplement(lit0) && !dUtils::AigNodeIsComplement(lit1))
            for (int j = 0; j < nWords; j++)
                vTruthMem[i * nWords + j] = ~vTruthMem[fanin0Id * nWords + j] & vTruthMem[fanin1Id * nWords + j];
        else
            for (int j = 0; j < nWords; j++)
                vTruthMem[i * nWords + j] = ~vTruthMem[fanin0Id * nWords + j] & ~vTruthMem[fanin1Id * nWords + j];
    }
    for (int j = 0; j < nWords; j++)
        vTruth[j] = vTruthMem[(subg->nSize - 1) * nWords + j];
    if (fCompRoot)
        truthUtil::truthNot(vTruth, vTruth, nVars);

    free(vTruthMem);
}

 void resynCut(const int * vResynInd, const int * vCutTable, const int * vCutSizes, const int * vNumSaved, 
                         const uint64 * htKeys, const uint32 * htValues, int htCapacity, const int * pLevels, 
                         uint64 * vSubgTable, int * vSubgLinks, int * vSubgLens, int * pSubgTableNext,
                         unsigned * vTruth, const int * vTruthRanges, const unsigned * vTruthElem, int nMaxCutSize, int nResyn) {
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int rootId;
    int nVars, nWords, nSaved, nAdded0, nAdded1;
    int nNewLevel0, nNewLevel1;
    int startIdx, endIdx;
    VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> vecsMem;
    subgUtil::Subg<SUBG_CAP> subg0, subg1;
    subgUtil::Subg<SUBG_CAP> * pSubg;
    int fSelectedSubg;

    for (; idx < nResyn; idx += nThreads) {
        rootId = vResynInd[idx];
        nVars = vCutSizes[rootId];
        nSaved = vNumSaved[rootId];
        nWords = dUtils::TruthWordNum(nVars);
        fSelectedSubg = -1;

        startIdx = (idx == 0 ? 0 : vTruthRanges[idx - 1]);
        endIdx = vTruthRanges[idx];
        assert(endIdx - startIdx == nWords);

        
        
        
        
        

        
        
        
        

        minatoIsop(vTruth + startIdx, nVars, &vecsMem);
        sopFactor(vecsMem.pArray, vecsMem.nSize, 0, &vCutTable[rootId * CUT_TABLE_SIZE], nVars, &vecsMem, &subg0);
        nAdded0 = evaluateSubg(rootId, &nNewLevel0, &vCutTable[rootId * CUT_TABLE_SIZE], 
                              nVars, nSaved, 1000000000, pLevels, htKeys, htValues, htCapacity, &subg0);
        if (nAdded0 > -1) {
            fSelectedSubg = 0;
        }

        
        truthUtil::truthNot(vTruth + startIdx, vTruth + startIdx, nVars);
        minatoIsop(vTruth + startIdx, nVars, &vecsMem);
        sopFactor(vecsMem.pArray, vecsMem.nSize, 1, &vCutTable[rootId * CUT_TABLE_SIZE], nVars, &vecsMem, &subg1);
        nAdded1 = evaluateSubg(rootId, &nNewLevel1, &vCutTable[rootId * CUT_TABLE_SIZE], 
                              nVars, nSaved, 1000000000, pLevels, htKeys, htValues, htCapacity, &subg1);
        if (nAdded1 > -1) {
            if (nAdded0 == -1)
                fSelectedSubg = 1;
            else {
                if (nAdded1 < nAdded0 || (nAdded1 == nAdded0 && (subg1.isConst() || nNewLevel1 < nNewLevel0)))
                    fSelectedSubg = 1;
            }
        }
        
        
        
        
        
        if (fSelectedSubg == -1) {
            
            vSubgLens[idx] = 0;
            continue;
        }
        pSubg = (fSelectedSubg == 0 ? &subg0 : &subg1);
        vSubgLens[idx] = pSubg->nSize - nVars;
        assert(vSubgLens[idx] > 0);
        assert(vSubgLinks[idx] == -1);
        
        

        int currRowIdx, lastRowIdx, columnPtr;
        currRowIdx = idx, columnPtr = 0;
        vSubgLinks[currRowIdx] = 0;
        for (int i = nVars; i < pSubg->nSize; i++) {
            if (columnPtr == SUBG_TABLE_SIZE) {
                
                lastRowIdx = currRowIdx;
                currRowIdx = sequentialAdd(pSubgTableNext, 1);
                assert(currRowIdx < 2 * nResyn - 1);
                assert(vSubgLinks[currRowIdx] == -1);
                
                vSubgLinks[lastRowIdx] = currRowIdx;
                vSubgLinks[currRowIdx] = 0;
                columnPtr = 0;
            }
            vSubgTable[currRowIdx * SUBG_TABLE_SIZE + (columnPtr++)] = pSubg->pArray[i];
        }

        
        
        
        
        
        
    }
}

 void factorFromTruth(const int * vCuts, const int * vCutRanges, 
                                uint64 * vSubgTable, int * vSubgLinks, int * vSubgLens, int * pSubgTableNext,
                                const unsigned * vTruth, const unsigned * vTruthNeg, const int * vTruthRanges, 
                                const unsigned * vTruthElem, int nResyn) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    int nVars;
    int cutStartIdx, cutEndIdx, truthStartIdx, truthEndIdx;
    int fNeg = 0;
    VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> vecsMem;
    subgUtil::Subg<SUBG_CAP> subg;

    
    if (idx < 2 * nResyn) {
        if (idx >= nResyn) {
            idx -= nResyn;
            fNeg = 1;
        }

        cutStartIdx = (idx == 0 ? 0 : vCutRanges[idx - 1]);
        cutEndIdx = vCutRanges[idx];
        nVars = cutEndIdx - cutStartIdx;

        truthStartIdx = (idx == 0 ? 0 : vTruthRanges[idx - 1]);
        truthEndIdx = vTruthRanges[idx];
        assert(truthEndIdx - truthStartIdx == dUtils::TruthWordNum(nVars));

        const unsigned * pTruth = (fNeg ? vTruthNeg + truthStartIdx : vTruth + truthStartIdx);

        
        minatoIsop(pTruth, nVars, &vecsMem);
        
        sopFactor(vecsMem.pArray, vecsMem.nSize, fNeg, vCuts + cutStartIdx, nVars, &vecsMem, &subg);
        

        
        int currRowIdx, lastRowIdx, columnPtr;
        currRowIdx = 2 * idx + fNeg; 
        columnPtr = 0;

        vSubgLens[currRowIdx] = subg.nSize - nVars;
        assert(vSubgLens[currRowIdx] > 0);
        assert(vSubgLinks[currRowIdx] == -1);
        vSubgLinks[currRowIdx] = 0;
        for (int i = nVars; i < subg.nSize; i++) {
            if (columnPtr == SUBG_TABLE_SIZE) {
                
                lastRowIdx = currRowIdx;
                currRowIdx = sequentialAdd(pSubgTableNext, 1);
                assert(currRowIdx < 4 * nResyn - 1);
                assert(vSubgLinks[currRowIdx] == -1);
                
                vSubgLinks[lastRowIdx] = currRowIdx;
                vSubgLinks[currRowIdx] = 0;
                columnPtr = 0;
            }
            vSubgTable[currRowIdx * SUBG_TABLE_SIZE + (columnPtr++)] = subg.pArray[i];
        }
        

        
        
        
        
        
        
    }
}


