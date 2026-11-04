#include "serial_ops.h"
#include <tuple>
#include <vector>
#include <ctime>
#include <climits>
#include "refactor.h"
#include "mffc.cuh"
#include "truth.cuh"
#include "strash.cuh"
#include "tables.cuh"
#include "common.h"
#include "alg_factor.cuh"

using namespace sop;

struct isSmallMFFC {
     
    bool operator()(const int elem) const {
        return elem != -1 && elem < 2;
    }
};

struct bitwiseNot {
     
    unsigned operator()(const unsigned elem) const {
        return ~elem;
    }
};

struct identity {
    template <typename T>
      T operator()(const T& x) const { return x; }
};



 void printMffcCut(int * vCutTable, int * vCutSizes, int * vConeSizes,
                             const int * pFanin0, const int * pFanin1, 
                             int nNodes, int nPIs, int nPOs) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx != 0)
        return;

    int counter = 0;
    for (int i = 0; i < nNodes; i++) {
        int id = i + nPIs + 1;
        if (vCutSizes[id] == -1)
            continue;
        counter++;
        
        printf("root: %d, cone size: %d | ", id, vConeSizes[id]);
        for (int j = 0; j < vCutSizes[id]; j++) {
            printf("%d ", vCutTable[id * CUT_TABLE_SIZE + j]);
        }
        printf("\n");
    }
    printf("Total number of MFFCs: %d\n", counter);
}


template <bool useHashtable = false>
 void recordMFFC(const int * vRoots, 
                           const int * pFanin0, const int * pFanin1, 
                           const int * pNumFanouts, const int * pLevels, 
                           int * vCutTable, int * vCutSizes, int * vConeSizes, 
                           int nPIs, int nMaxCutSize, int nRoots) {
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int rootId, nSaved;

    for (; idx < nRoots; idx += nThreads) {
        rootId = vRoots[idx];

        nSaved = Aig::findReconvMFFCCut<CUT_TABLE_SIZE, STACK_SIZE, useHashtable>(
            rootId, pFanin0, pFanin1, pNumFanouts, pLevels, 
            vCutTable, vCutSizes, nPIs, nMaxCutSize
        );
        vConeSizes[rootId] = nSaved;
    }
}

 void setStatus(const int * vRoots,
                          const int * vCutTable, const int * vCutSizes,
                          int * vNodesStatus,
                          int nPIs, int nRoots) {
    
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int rootId, nodeId, nCutSize;

    for (; idx < nRoots; idx += nThreads) {
        rootId = vRoots[idx];

        const int * vCutRoot = &vCutTable[rootId * CUT_TABLE_SIZE];
        nCutSize = vCutSizes[rootId];
        for (int i = 0; i < nCutSize; i++) {
            nodeId = vCutRoot[i];
            
            if (dUtils::AigIsNode(nodeId, nPIs) && vCutSizes[nodeId] == -1)
                vNodesStatus[nodeId] = 1;
        }
    }
}

 void getCutTruthRanges(const int * vResynRoots, const int * vCutSizes, 
                                  int * vCutRanges, int * vTruthRanges, int nResyn) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nResyn) {
        int nodeId = vResynRoots[idx];
        int cutSize = vCutSizes[nodeId];
        assert(cutSize > 0);
        vCutRanges[idx] = cutSize;
        vTruthRanges[idx] = dUtils::TruthWordNum(cutSize);
    }
}

 int evalSubgNumAdded(int rootId, int * pNewRootLevel, const int * vCurrCut, int nVars, 
                                int nNodeMax, int nLevelMax, const int * pLevels, const int * vNode2ConeResynIdx,
                                const uint64 * htKeys, const uint32 * htValues, int htCapacity,
                                const uint64 * vSubgTable, const int * vSubgLinks, const int * vSubgLens, 
                                int subgIdx) {
    int i, counter, temp;
    int lit0, lit1, id0, id1, func0, func1, currId, fCompRoot, newLevel;
    uint32 retrId;
    int vFuncs[SUBG_CAP], vLevels[SUBG_CAP];
    int length = vSubgLens[subgIdx] + nVars;
    int currRowIdx, columnPtr;

    assert(vSubgLens[subgIdx] > 0);

    
    if (vSubgLens[subgIdx] == 1) {
        subgUtil::unbindAndNodeKeyFlag(vSubgTable[subgIdx * SUBG_TABLE_SIZE], &lit0, &lit1, &fCompRoot);
        if (lit0 == lit1)
            return 0;
    }

    
    for (i = 0; i < nVars; i++) {
        vFuncs[i] = vCurrCut[i];
        vLevels[i] = pLevels[vCurrCut[i]];
    }

    counter = 0;
    currRowIdx = subgIdx, columnPtr = 0;
    for (i = nVars; i < length; i++) {
        if (columnPtr == SUBG_TABLE_SIZE) {
            
            columnPtr = 0;
            currRowIdx = vSubgLinks[currRowIdx];
        }
        
        subgUtil::unbindAndNodeKeyFlag(
            vSubgTable[currRowIdx * SUBG_TABLE_SIZE + (columnPtr++)], 
            &lit0, &lit1, &fCompRoot
        );
        assert(lit0 < lit1);
        id0 = dUtils::AigNodeID(lit0), id1 = dUtils::AigNodeID(lit1);
        assert(id0 < i && id1 < i);
        func0 = vFuncs[id0], func1 = vFuncs[id1]; 

        
        if (func0 != -1 && func1 != -1) {
            func0 = dUtils::AigNodeLitCond(func0, dUtils::AigNodeIsComplement(lit0));
            func1 = dUtils::AigNodeLitCond(func1, dUtils::AigNodeIsComplement(lit1));
            if (func0 > func1) 
                temp = func0, func0 = func1, func1 = temp;
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            assert(func0 <= func1);

            retrId = Aig::retrieveHashTableCheckTrivial(func0, func1, htKeys, htValues, htCapacity);
            if (retrId == (HASHTABLE_EMPTY_VALUE<uint64, uint32>))
                currId = -1;
            else
                currId = (int)retrId;
            
            if (retrId == (uint32)rootId)
                return -1;
        } else
            currId = -1;
        
        
        
        
        if (currId == -1 || vNode2ConeResynIdx[currId] != -1) {
            if (++counter > nNodeMax)
                return -1;
        }
        
        newLevel = 1 + max(vLevels[id0], vLevels[id1]);
        if (currId != -1) {
            
            if (currId == 0) 
                newLevel = 0;
            else if (currId == dUtils::AigNodeID(func0))
                newLevel = vLevels[id0];
            else if (currId == dUtils::AigNodeID(func1))
                newLevel = vLevels[id1];
        }
        if (newLevel > nLevelMax)
            return -1;
        
        
        vFuncs[i] = currId;
        vLevels[i] = newLevel;
    }
    *pNewRootLevel = vLevels[length - 1];
    return counter;
}

 void evalFactoredForm(const int * vResynRoots, const int * vCuts, const int * vCutRanges,
                                 const int * vNumSaved, const int * pLevels, const int * vNode2ConeResynIdx, 
                                 const uint64 * htKeys, const uint32 * htValues, int htCapacity,
                                 const uint64 * vSubgTable, const int * vSubgLinks, const int * vSubgLens, 
                                 int * vSelectedSubgInd, int nResyn) {
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int coneIdx, rootId;
    int nVars, nSaved, nAdded, nOtherAdded, nNewLevel, nOtherNewLevel;
    int startIdx, endIdx;
    unsigned warpMask;
    int fSelectedSubg;

    for (; idx < 2 * nResyn; idx += nThreads) {
        warpMask = 0;
        coneIdx = idx >> 1;
        rootId = vResynRoots[coneIdx];
        
        startIdx = (coneIdx == 0 ? 0 : vCutRanges[coneIdx - 1]);
        endIdx = vCutRanges[coneIdx];
        nVars = endIdx - startIdx;
        nSaved = vNumSaved[rootId];

        nAdded = evalSubgNumAdded(
            rootId, &nNewLevel, vCuts + startIdx, 
            nVars, nSaved, 1000000000, pLevels, vNode2ConeResynIdx, 
            htKeys, htValues, htCapacity, vSubgTable, vSubgLinks, vSubgLens, idx
        );
        nOtherAdded = evalSubgNumAdded(
            rootId, &nOtherNewLevel, vCuts + startIdx, nVars, nSaved,
            1000000000, pLevels, vNode2ConeResynIdx, htKeys, htValues,
            htCapacity, vSubgTable, vSubgLinks, vSubgLens, idx ^ 1); 
        
        
        if (idx % 2 == 0) {
            
            fSelectedSubg = -1;
            if (nAdded > -1)
                fSelectedSubg = 0;
            if (nOtherAdded > -1) {
                if (nAdded == -1)
                    fSelectedSubg = 1;
                else if (nOtherAdded < nAdded || (nOtherAdded == nAdded && 
                         (vSubgLens[idx + 1] == 1 || nOtherNewLevel < nNewLevel)))
                    fSelectedSubg = 1;
            }

            
            vSelectedSubgInd[coneIdx] = (fSelectedSubg == -1 ? -1 : idx + fSelectedSubg);
        }
    }

}

 void duplicateHashTableWithoutMFFCs(const int * vNode2ConeResynIdx, const int * vSelectedSubgInd,
                                               const uint64 * htKeys, const uint32 * htValues, int htCapacity,
                                               uint64 * htDestKeys, uint32 * htDestValues, int htDestCapacity) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < htCapacity && htKeys[idx] != HASHTABLE_EMPTY_KEY<uint64, uint32>) {
        int nodeId = htValues[idx];
        int coneResynIdx = vNode2ConeResynIdx[nodeId];
        
        
        
        if (coneResynIdx == -1 || vSelectedSubgInd[coneResynIdx] == -1) {
            insert_single_no_update<uint64, uint32>(htDestKeys, htDestValues, 
                                                    htKeys[idx], htValues[idx], htDestCapacity);
        }
    }
}

 void checkSingleVarSubg(const uint64 * vSubgTable, const int * vSubgLinks, const int * vSubgLens,
                                   const int * vResynRoots, const int * vSelectedSubgInd, int * vOldRoot2NewRootLits, 
                                   int * vFinishedMark, int nObjs, int nResyn) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nResyn) {
        int subgIdx = vSelectedSubgInd[idx];
        int rootId = vResynRoots[idx];
        int lit0, lit1, fComp;
        
        if (subgIdx == -1) {
            
            vFinishedMark[idx] = 1;
        } else if (vSubgLens[subgIdx] == 1) {
            
            subgUtil::unbindAndNodeKeyFlag(vSubgTable[subgIdx * SUBG_TABLE_SIZE], &lit0, &lit1, &fComp);
            if (lit0 == lit1) {
                assert(dUtils::AigNodeID(lit0) < nObjs); 
                assert(fComp == dUtils::AigNodeIsComplement(lit0));

                vOldRoot2NewRootLits[rootId] = lit0;
                vFinishedMark[idx] = 1;
            }
        }
    }
}


 void insertSubgIter(int iter, const int * vResynIdSeq,
                               const int * vCuts, const int * vCutRanges,
                               uint64 * htDestKeys, uint32 * htDestValues, int htDestCapacity,
                               uint64 * vSubgTable, const int * vSubgLinks, const int * vSubgLens,
                               const int * vSelectedSubgInd, int idCounter, int nReplace) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nReplace) {
        int startIdx, endIdx, nVars;
        int lit0, lit1, id0, id1, fanin0, fanin1, fComp, temp;
        uint32 temp0, temp1;
        uint64 key;
        int currRowIdx, columnPtr;
        int subgRows[SUBG_CAP / SUBG_TABLE_SIZE];
        int resynIdx = vResynIdSeq[idx];
        int subgIdx = vSelectedSubgInd[resynIdx];

        startIdx = (resynIdx == 0 ? 0 : vCutRanges[resynIdx - 1]);
        endIdx = vCutRanges[resynIdx];
        nVars = endIdx - startIdx;
        const int * vCurrCut = vCuts + startIdx;

        assert(iter < vSubgLens[subgIdx]);
        assert(iter < SUBG_CAP);
        
        currRowIdx = subgIdx, columnPtr = iter % SUBG_TABLE_SIZE;
        subgRows[0] = currRowIdx;
        for (int i = 0; i < (iter / SUBG_TABLE_SIZE); i++) {
            currRowIdx = vSubgLinks[currRowIdx];
            subgRows[i + 1] = currRowIdx;
        }
        subgUtil::unbindAndNodeKeyFlag(vSubgTable[currRowIdx * SUBG_TABLE_SIZE + columnPtr], 
                                       &lit0, &lit1, &fComp);
        id0 = dUtils::AigNodeID(lit0), id1 = dUtils::AigNodeID(lit1);

        
        if (id0 < nVars) {
            fanin0 = vCurrCut[id0]; 
            fanin0 = dUtils::AigNodeLitCond(fanin0, dUtils::AigNodeIsComplement(lit0));
        } else {
            id0 -= nVars;
            assert(id0 < iter);
            currRowIdx = subgRows[id0 / SUBG_TABLE_SIZE], columnPtr = id0 % SUBG_TABLE_SIZE;
            unbindAndNodeKeys(vSubgTable[currRowIdx * SUBG_TABLE_SIZE + columnPtr], &temp0, &temp1);
            assert(temp0 == 0); 
            fanin0 = (int)temp1; 
            fanin0 = dUtils::AigNodeNotCond(fanin0, dUtils::AigNodeIsComplement(lit0));
        }
        if (id1 < nVars) {
            fanin1 = vCurrCut[id1]; 
            fanin1 = dUtils::AigNodeLitCond(fanin1, dUtils::AigNodeIsComplement(lit1));
        } else {
            id1 -= nVars;
            assert(id1 < iter);
            currRowIdx = subgRows[id1 / SUBG_TABLE_SIZE], columnPtr = id1 % SUBG_TABLE_SIZE;
            unbindAndNodeKeys(vSubgTable[currRowIdx * SUBG_TABLE_SIZE + columnPtr], &temp0, &temp1);
            assert(temp0 == 0); 
            fanin1 = (int)temp1; 
            fanin1 = dUtils::AigNodeNotCond(fanin1, dUtils::AigNodeIsComplement(lit1));
        }
        if (fanin0 > fanin1) 
            temp = fanin0, fanin0 = fanin1, fanin1 = temp;

        
        temp0 = checkTrivialAndCases(fanin0, fanin1);
        if (temp0 == HASHTABLE_EMPTY_VALUE<uint64, uint32>) {
            
            assert(fanin0 < fanin1);
            key = formAndNodeKey(fanin0, fanin1);
            
            insert_single_no_update<uint64, uint32>(htDestKeys, htDestValues, key, 
                                                    (uint32)(idCounter + idx), htDestCapacity);
        }
        
        key = subgUtil::formAndNodeKeyFlag(fanin0, fanin1, fComp);
        currRowIdx = subgRows[iter / SUBG_TABLE_SIZE], columnPtr = iter % SUBG_TABLE_SIZE;
        vSubgTable[currRowIdx * SUBG_TABLE_SIZE + columnPtr] = key;
    }
}

 void updateInsertedIdsIter(int iter, const int * vResynRoots, const int * vResynIdSeq,
                                      const uint64 * htDestKeys, const uint32 * htDestValues, int htDestCapacity,
                                      uint64 * vSubgTable, const int * vSubgLinks, const int * vSubgLens,
                                      const int * vSelectedSubgInd, int * vOldRoot2NewRootLits, int * vFinishedMark, 
                                      int nReplace) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nReplace) {
        int fanin0, fanin1, fComp;
        uint32 temp0;
        uint64 key;
        int currRowIdx, columnPtr;
        int resynIdx = vResynIdSeq[idx];
        int subgIdx = vSelectedSubgInd[resynIdx];
        int oldRootId = vResynRoots[resynIdx];

        assert(iter < vSubgLens[subgIdx]);
        assert(iter < SUBG_CAP);
        
        currRowIdx = subgIdx, columnPtr = iter % SUBG_TABLE_SIZE;
        for (int i = 0; i < (iter / SUBG_TABLE_SIZE); i++)
            currRowIdx = vSubgLinks[currRowIdx];
        subgUtil::unbindAndNodeKeyFlag(vSubgTable[currRowIdx * SUBG_TABLE_SIZE + columnPtr], 
                                       &fanin0, &fanin1, &fComp);
        
        
        temp0 = checkTrivialAndCases(fanin0, fanin1);
        if (temp0 == HASHTABLE_EMPTY_VALUE<uint64, uint32>) {
            
            assert(fanin0 < fanin1);
            key = formAndNodeKey(fanin0, fanin1);
            temp0 = retrieve_single<uint64, uint32>(htDestKeys, htDestValues, key, htDestCapacity); 
            temp0 = temp0 << 1; 
        }
        
        
        key = formAndNodeKey(0, temp0);
        vSubgTable[currRowIdx * SUBG_TABLE_SIZE + columnPtr] = key;

        
        if (iter == vSubgLens[subgIdx] - 1) {
            vFinishedMark[idx] = 1;
            
            vOldRoot2NewRootLits[oldRootId] = dUtils::AigNodeNotCond(temp0, fComp);
        }
    }
}

 void checkInsertion(const int * vResynRoots, const int * vOldRoot2NewRootLits, 
                               const int * vSelectedSubgInd, int nResyn) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nResyn) {
        int subgIdx = vSelectedSubgInd[idx];
        int rootId = vResynRoots[idx];
        if (subgIdx != -1) {
            assert(vOldRoot2NewRootLits[rootId] != -1);
        }
    }
}

 void unbindKeysUpdateOldRoots(const int * vOldRoot2NewRootLits, 
                                         const uint64 * vReconstructedKeys, const uint32 * vReconstructedIds,
                                         int * vFanin0New, int * vFanin1New, int nEntries, int nObjs, int nBufferLen) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nEntries) {
        uint32 lit0, lit1, nodeId;
        int newLit0, newLit1;
        unbindAndNodeKeys(vReconstructedKeys[idx], &lit0, &lit1);
        nodeId = vReconstructedIds[idx];
        assert(nodeId < nBufferLen);
        if (nodeId < nObjs && vOldRoot2NewRootLits[nodeId] != -1) {
            
            
            newLit0 = dUtils::AigConst1;
            newLit1 = vOldRoot2NewRootLits[nodeId];
        } else {
            newLit0 = (int)lit0, newLit1 = (int)lit1;
        }

        vFanin0New[nodeId] = newLit0;
        vFanin1New[nodeId] = newLit1;
    }
}

int insertMFFCs(uint64 * htDestKeys, uint32 * htDestValues, int htDestCapacity,
                uint64 * vSubgTable, int * vSubgLinks, int * vSubgLens, 
                const int * vResynRoots, const int * vCuts, const int * vCutRanges,
                const int * vSelectedSubgInd, int * vOldRoot2NewRootLits, 
                int nObjs, int nResyn) {
    
    
    int * vResynIdSeq, * vFinishedMark, * pNewListEnd;
    hostAlloc(&vResynIdSeq, nResyn * sizeof(int));
    hostAlloc(&vFinishedMark, nResyn * sizeof(int));
    hostSet(vFinishedMark, 0, nResyn * sizeof(int));
    serial::sequence(serial::device, vResynIdSeq, vResynIdSeq + nResyn);

    
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { checkSingleVarSubg(
        vSubgTable, vSubgLinks, vSubgLens, vResynRoots, vSelectedSubgInd, vOldRoot2NewRootLits, 
        vFinishedMark, nObjs, nResyn
    ); });
    hostSynchronize();
    pNewListEnd = serial::remove_if(serial::device, vResynIdSeq, vResynIdSeq + nResyn, 
                                    vFinishedMark, identity{});
    assert(pNewListEnd - vResynIdSeq <= nResyn);
    int nReplace = pNewListEnd - vResynIdSeq;
    printf("Number of subgraphs to be inserted: %d\n", nReplace);

    int iter = 0; 
    int idCounter = nObjs; 
    while (nReplace > 0) {
        hostSet(vFinishedMark, 0, nReplace * sizeof(int));
        launch(NUM_BLOCKS(nReplace, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { insertSubgIter(
            iter, vResynIdSeq, vCuts, vCutRanges, htDestKeys, htDestValues, htDestCapacity, 
            vSubgTable, vSubgLinks, vSubgLens, vSelectedSubgInd, idCounter, nReplace
        ); });
        hostSynchronize();
        launch(NUM_BLOCKS(nReplace, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { updateInsertedIdsIter(
            iter, vResynRoots, vResynIdSeq, htDestKeys, htDestValues, htDestCapacity, 
            vSubgTable, vSubgLinks, vSubgLens, vSelectedSubgInd, vOldRoot2NewRootLits, 
            vFinishedMark, nReplace
        ); });
        hostSynchronize();
        
        assert(idCounter + nReplace < (INT_MAX / 2));
        idCounter += nReplace;

        
        pNewListEnd = serial::remove_if(serial::device, vResynIdSeq, vResynIdSeq + nReplace, 
                                        vFinishedMark, identity{});
        hostSynchronize();
        assert(pNewListEnd - vResynIdSeq <= nReplace);
        nReplace = pNewListEnd - vResynIdSeq;
        
        iter++;
        printf("iter %d: number of subgraphs remained: %d\n", iter, nReplace);
    }

    
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { checkInsertion(
        vResynRoots, vOldRoot2NewRootLits, vSelectedSubgInd, nResyn
    ); });
    hostSynchronize();

    printf("Insertion complete, idCounter = %d\n", idCounter);

    hostFree(vFinishedMark);
    hostFree(vResynIdSeq);
    return idCounter;
}

inline int isRedundantNode(int nodeId, int nPIs, const int * fanin0) {
    return nodeId > nPIs && fanin0[nodeId] == dUtils::AigConst1;
}

int topoSortGetLevel(int nodeId, int nPIs, int * levels, const int * fanin0, const int * fanin1) {
    
    assert(nodeId <= nPIs || fanin0[nodeId] != -1);

    if (levels[nodeId] != -1)
        return levels[nodeId];
    if (isRedundantNode(nodeId, nPIs, fanin0))
        return (levels[nodeId] = 
                topoSortGetLevel(AigNodeID(fanin1[nodeId]), nPIs, levels, fanin0, fanin1));
    return (levels[nodeId] = 
            1 + max(
                topoSortGetLevel(AigNodeID(fanin0[nodeId]), nPIs, levels, fanin0, fanin1),
                topoSortGetLevel(AigNodeID(fanin1[nodeId]), nPIs, levels, fanin0, fanin1)
            ));
}

std::tuple<int, int *, int *, int *, int>
reorder(int * vFanin0New, int * vFanin1New, int * pOuts,
        int nPIs, int nPOs, int nObjs, int nBufferLen) {
    
    int * vhFanin0, * vhFanin1, * vhLevels, * vhNewInd;
    int * vhFanin0New, * vhFanin1New, * vhOutsNew;

    int nNodesNew, nObjsNew;

    
    hostPinnedAlloc(&vhFanin0, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhFanin1, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhLevels, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhNewInd, nBufferLen * sizeof(int), 0);

    hostCopy(vhFanin0, vFanin0New, nBufferLen * sizeof(int), 0);
    hostCopy(vhFanin1, vFanin1New, nBufferLen * sizeof(int), 0);
    memset(vhLevels, -1, nBufferLen * sizeof(int));

    printf("Start reordering ...\n");
    auto cpuSequentialStartTime = clock();

    
    for (int i = 0; i <= nPIs; i++)
        vhLevels[i] = 0;
    for (int i = nPIs + 1; i < nBufferLen; i++)
        if (vhFanin0[i] != -1) {
            topoSortGetLevel(i, nPIs, vhLevels, vhFanin0, vhFanin1);
        }
    
    
    int nMaxLevel = 0;
    std::vector<int> vLevelNodesCount(1, 0);
    for (int i = nPIs + 1; i < nBufferLen; i++)
        if (vhFanin0[i] != -1 && !isRedundantNode(i, nPIs, vhFanin0)) {
            assert(vhLevels[i] > 0);
            if (vhLevels[i] > nMaxLevel) {
                while (vLevelNodesCount.size() < vhLevels[i] + 1)
                    vLevelNodesCount.push_back(0);
                nMaxLevel = vhLevels[i];
            }
            assert(vhLevels[i] < vLevelNodesCount.size());
            vLevelNodesCount[vhLevels[i]]++;
        }
    assert(vLevelNodesCount[0] == 0);
    
    for (int i = 1; i <= nMaxLevel; i++)
        vLevelNodesCount[i] += vLevelNodesCount[i - 1];
    nNodesNew = vLevelNodesCount.back();
    nObjsNew = nNodesNew + nPIs + 1;
    
    
    for (int i = nBufferLen - 1; i > nPIs; i--)
        if (vhFanin0[i] != -1 && !isRedundantNode(i, nPIs, vhFanin0))
            vhNewInd[i] = (--vLevelNodesCount[vhLevels[i]]) + nPIs + 1;
    
    for (int i = 0; i <= nPIs; i++)
        vhNewInd[i] = i;


    
    vhFanin0New = (int *) malloc(nObjsNew * sizeof(int));
    vhFanin1New = (int *) malloc(nObjsNew * sizeof(int));
    vhOutsNew = (int *) malloc(nPOs * sizeof(int));
    memset(vhFanin0New, -1, nObjsNew * sizeof(int));
    memset(vhFanin1New, -1, nObjsNew * sizeof(int));

    for (int i = nPIs + 1; i < nBufferLen; i++)
        if (vhFanin0[i] != -1 && !isRedundantNode(i, nPIs, vhFanin0)) {
            assert(vhFanin0New[vhNewInd[i]] == -1 && vhFanin1New[vhNewInd[i]] == -1);
            
            int lit, propLit = vhFanin0[i];
            while(isRedundantNode(AigNodeID(propLit), nPIs, vhFanin0))
                propLit = dUtils::AigNodeNotCond(vhFanin1[AigNodeID(propLit)], AigNodeIsComplement(propLit));
            lit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(propLit)], AigNodeIsComplement(propLit));

            vhFanin0New[vhNewInd[i]] = lit;

            propLit = vhFanin1[i];
            while(isRedundantNode(AigNodeID(propLit), nPIs, vhFanin0))
                propLit = dUtils::AigNodeNotCond(vhFanin1[AigNodeID(propLit)], AigNodeIsComplement(propLit));
            lit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(propLit)], AigNodeIsComplement(propLit));
            vhFanin1New[vhNewInd[i]] = lit;

            if (vhFanin0New[vhNewInd[i]] > vhFanin1New[vhNewInd[i]]) {
                int temp = vhFanin0New[vhNewInd[i]];
                vhFanin0New[vhNewInd[i]] = vhFanin1New[vhNewInd[i]];
                vhFanin1New[vhNewInd[i]] = temp;
            }
        }
    
    
    for (int i = 0; i < nPOs; i++) {
        int oldId = AigNodeID(pOuts[i]);
        int lit, propLit;
        assert(oldId <= nPIs || vhFanin0[oldId] != -1);

        propLit = pOuts[i];
        while(isRedundantNode(AigNodeID(propLit), nPIs, vhFanin0))
            propLit = dUtils::AigNodeNotCond(vhFanin1[AigNodeID(propLit)], AigNodeIsComplement(propLit));
        lit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(propLit)], AigNodeIsComplement(propLit));

        vhOutsNew[i] = lit;
    }
    printf("Reordered network new nObjs: %d, original nObjs: %d\n", nObjsNew, nObjs);
    printf("Reordering complete!\n");
    printf(" ** CPU sequential time: %.2lf sec\n", (clock() - cpuSequentialStartTime) / (double) CLOCKS_PER_SEC);

    hostFree(vhFanin0);
    hostFree(vhFanin1);
    hostFree(vhLevels);
    hostFree(vhNewInd);

    return {nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nMaxLevel};
}


std::tuple<int, int *, int *, int *, int> 
refactorMFFCPerform(bool fUseZeros, int cutSize,
                    int nObjs, int nPIs, int nPOs, int nNodes, 
                    const int * d_pFanin0, const int * d_pFanin1, const int * d_pOuts, 
                    const int * d_pNumFanouts, const int * d_pLevel, 
                    int * pOuts, int * pNumFanouts) {
    int * vRoots, * vNodesStatus;
    int * vNodesIndices;
    int * vCutTable, * vCutSizes, * vNumSaved;
    int * vResynRoots;
    int * vCuts, * vCutRanges;
    int * vTruthRanges;
    unsigned * vTruths, * vTruthsNeg, * vTruthElem;
    int * vNode2ConeResynIdx;
    uint64 * vSubgTable;
    int * vSubgLinks, * vSubgLens, * pSubgTableNext;
    int * vSelectedSubgInd;
    int * vOldRoot2NewRootLits;
    uint64 * vReconstructedKeys;
    uint32 * vReconstructedIds;
    int * vFanin0New, * vFanin1New;
    
    int * pNewGlobalListEnd;
    int nResyn, nCutArrayLen, nTruthArrayLen;
    int currLen;

    hostAlloc(&vRoots, nObjs * sizeof(int));
    hostAlloc(&vNodesStatus, nObjs * sizeof(int));
    hostAlloc(&vNodesIndices, nObjs * sizeof(int));
    hostAlloc(&vResynRoots, nObjs * sizeof(int));

    hostAlloc(&vCutTable, (size_t)nObjs * CUT_TABLE_SIZE * sizeof(int));
    hostAlloc(&vCutSizes, nObjs * sizeof(int));
    hostAlloc(&vNumSaved, nObjs * sizeof(int));
    hostSet(vCutSizes, -1, nObjs * sizeof(int));
    hostSet(vNumSaved, -1, nObjs * sizeof(int));

    
    serial::sequence(serial::device, vNodesIndices, vNodesIndices + nObjs);

    
    pNewGlobalListEnd = serial::copy_if(serial::device, d_pOuts, d_pOuts + nPOs, 
                                        vRoots, dUtils::isNodeLit<int>(nPIs));
    currLen = pNewGlobalListEnd - vRoots;
    if (currLen == 0)
        return {-1, NULL, NULL, NULL, -1};
    printf("Gathered %d POs\n", currLen);
    serial::transform(serial::device, vRoots, pNewGlobalListEnd, vRoots, dUtils::getNodeID());
    
    serial::sort(serial::device, vRoots, pNewGlobalListEnd);
    pNewGlobalListEnd = serial::unique(serial::device, vRoots, pNewGlobalListEnd);
    currLen = pNewGlobalListEnd - vRoots;

    int levelCount = 0;
    printf("Level %d, global list len %d\n", levelCount, currLen);

    while (currLen > 0) {
        hostSet(vNodesStatus, 0, nObjs * sizeof(int));

        launch(NUM_BLOCKS(currLen, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { recordMFFC<false>(
            vRoots, d_pFanin0, d_pFanin1, d_pNumFanouts, d_pLevel, 
            vCutTable, vCutSizes, vNumSaved, 
            nPIs, cutSize, currLen
        ); });
        hostSynchronize();

        launch(NUM_BLOCKS(currLen, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { setStatus(
            vRoots, vCutTable, vCutSizes, vNodesStatus, nPIs, currLen
        ); });
        hostSynchronize();

        pNewGlobalListEnd = serial::copy_if(
            serial::device, vNodesIndices, vNodesIndices + nObjs, 
            vNodesStatus, vRoots, dUtils::isOne<int>()
        );
        currLen = pNewGlobalListEnd - vRoots;
        
        levelCount++;
        printf("Level %d, global list len %d\n", levelCount, currLen);
    }
    hostFree(vRoots);
    hostFree(vNodesStatus);

    
    serial::replace_if(serial::device, vCutSizes, vCutSizes + nObjs, vNumSaved, isSmallMFFC(), -1);

    
    

    
    pNewGlobalListEnd = serial::copy_if(
        serial::device, vNodesIndices + nPIs + 1, vNodesIndices + nObjs, 
        vCutSizes + nPIs + 1, vResynRoots, dUtils::notEqualsVal<int, -1>()
    );
    nResyn = pNewGlobalListEnd - vResynRoots;
    printf("Total number of cones to be resyned: %d\n", nResyn);
    if (nResyn == 0) {
        hostFree(vCutTable);
        hostFree(vCutSizes);
        hostFree(vNumSaved);
        hostFree(vNodesIndices);
        hostFree(vResynRoots);
        return {-1, NULL, NULL, NULL, -1};
    }

    hostAlloc(&vCutRanges, nResyn * sizeof(int));
    hostAlloc(&vTruthRanges, nResyn * sizeof(int));

    
    
    pNewGlobalListEnd = serial::copy_if(
        serial::device, vCutSizes + nPIs + 1, vCutSizes + nObjs, 
        vCutRanges, dUtils::notEqualsVal<int, -1>()
    );
    assert(pNewGlobalListEnd - vCutRanges == nResyn);
    serial::sort_by_key(serial::device, vCutRanges, vCutRanges + nResyn, vResynRoots);

    
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { getCutTruthRanges(
        vResynRoots, vCutSizes, vCutRanges, vTruthRanges, nResyn); });
    hostSynchronize();
    serial::inclusive_scan(serial::device, vCutRanges, vCutRanges + nResyn, vCutRanges);
    serial::inclusive_scan(serial::device, vTruthRanges, vTruthRanges + nResyn, vTruthRanges);
    hostSynchronize();

    hostCopy(&nCutArrayLen, &vCutRanges[nResyn - 1], sizeof(int), 0);
    hostCopy(&nTruthArrayLen, &vTruthRanges[nResyn - 1], sizeof(int), 0);
    hostSynchronize();
    hostAlloc(&vCuts, nCutArrayLen * sizeof(int));
    hostAlloc(&vTruths, nTruthArrayLen * sizeof(unsigned));
    hostAlloc(&vTruthsNeg, nTruthArrayLen * sizeof(unsigned));
    gpuErrchk( hostAlloc(&vTruthElem, (size_t)cutSize * dUtils::TruthWordNum(cutSize) * sizeof(unsigned)) );

    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { Table::gatherTableToConsecutive<int, CUT_TABLE_SIZE>(
        vCutTable, vCutSizes, vResynRoots, vCutRanges, vCuts, nResyn
    ); });
    hostSynchronize();
    hostFree(vCutTable);

    
    hostAlloc(&vNode2ConeResynIdx, nObjs * sizeof(int));
    hostSet(vNode2ConeResynIdx, -1, nObjs * sizeof(int));

    launch(1, 1, [&] { Aig::getElemTruthTable(vTruthElem, cutSize); });
    hostSynchronize();
    auto startTruthTime = clock();
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { Aig::getCutTruthTableConsecutive<STACK_SIZE>(
        d_pFanin0, d_pFanin1, vNumSaved, vResynRoots, vCuts, vCutRanges, 
        vTruths, vTruthRanges, vTruthElem, nResyn, nPIs, cutSize, vNode2ConeResynIdx
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    serial::transform(serial::device, vTruths, vTruths + nTruthArrayLen, vTruthsNeg, bitwiseNot()); 
    hostSynchronize();
    printf("Truth table computation time: %.2lf sec\n", (clock() - startTruthTime) / (double) CLOCKS_PER_SEC);

    
    
    
    
    int nResynGraphs = 2 * nResyn; 
    hostAlloc(&vSelectedSubgInd, nResyn * sizeof(int));
    hostAlloc(&vSubgTable, (size_t)2 * nResynGraphs * SUBG_TABLE_SIZE * sizeof(uint64));
    hostAlloc(&vSubgLinks, (size_t)2 * nResynGraphs * sizeof(int));
    hostAlloc(&vSubgLens, (size_t)nResynGraphs * sizeof(int));
    hostAlloc(&pSubgTableNext, sizeof(int));
    hostSet(vSubgLinks, -1, (size_t)2 * nResynGraphs * sizeof(int));
    hostSet(vSubgLens, -1, (size_t)nResynGraphs * sizeof(int));
    hostCopy(pSubgTableNext, &nResynGraphs, sizeof(int), 0);
    hostSynchronize();

    auto startResynTime = clock();
    launch(NUM_BLOCKS(nResynGraphs, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { factorFromTruth(
        vCuts, vCutRanges, vSubgTable, vSubgLinks, vSubgLens, pSubgTableNext,
        vTruths, vTruthsNeg, vTruthRanges, vTruthElem, nResyn
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    printf("ISOP + factor time: %.2lf sec\n", (clock() - startResynTime) / (double) CLOCKS_PER_SEC);

    
    HashTable<uint64, uint32> hashTable((int)(nObjs / (HT_LOAD_FACTOR * 1.5)));
    uint64 * htKeys = hashTable.get_keys_storage();
    uint32 * htValues = hashTable.get_values_storage();
    int htCapacity = hashTable.get_capacity();

    launch(NUM_BLOCKS(nNodes, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { Aig::buildHashTable(
        d_pFanin0, d_pFanin1, htKeys, htValues, htCapacity, nNodes, nPIs); });
    hostSynchronize();
    
    
    launch(NUM_BLOCKS(nResynGraphs, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { evalFactoredForm(
    
        vResynRoots, vCuts, vCutRanges, vNumSaved, d_pLevel, vNode2ConeResynIdx, 
        htKeys, htValues, htCapacity, vSubgTable, vSubgLinks, vSubgLens, vSelectedSubgInd, nResyn
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    

    
    
    HashTable<uint64, uint32> hashTableNew((int)(nObjs / HT_LOAD_FACTOR));
    uint64 * htNewKeys = hashTableNew.get_keys_storage();
    uint32 * htNewValues = hashTableNew.get_values_storage();
    int htNewCapacity = hashTableNew.get_capacity();
    launch(NUM_BLOCKS(htCapacity, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { duplicateHashTableWithoutMFFCs(
        vNode2ConeResynIdx, vSelectedSubgInd, htKeys, htValues, htCapacity, htNewKeys, htNewValues, htNewCapacity
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    hashTable.freeMem();

    
    hostAlloc(&vOldRoot2NewRootLits, nObjs * sizeof(int));
    hostSet(vOldRoot2NewRootLits, -1, nObjs * sizeof(int));
    int nBufferLen = insertMFFCs(htNewKeys, htNewValues, htNewCapacity, vSubgTable, vSubgLinks, vSubgLens,
                                 vResynRoots, vCuts, vCutRanges, vSelectedSubgInd, vOldRoot2NewRootLits, nObjs, nResyn);
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );

    
    hostAlloc(&vReconstructedKeys, nBufferLen * sizeof(uint64));
    hostAlloc(&vReconstructedIds, nBufferLen * sizeof(uint32));
    hostAlloc(&vFanin0New, nBufferLen * sizeof(int));
    hostAlloc(&vFanin1New, nBufferLen * sizeof(int));
    hostSet(vFanin0New, -1, nBufferLen * sizeof(int));
    hostSet(vFanin1New, -1, nBufferLen * sizeof(int));
    int nEntries = hashTableNew.retrieve_all(vReconstructedKeys, vReconstructedIds, nBufferLen, 1);
    hostSynchronize();
    hashTableNew.freeMem();

    
    launch(NUM_BLOCKS(nEntries, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { unbindKeysUpdateOldRoots(
        vOldRoot2NewRootLits, vReconstructedKeys, vReconstructedIds, 
        vFanin0New, vFanin1New, nEntries, nObjs, nBufferLen
    ); });
    hostSynchronize();

    // A fanin-key hash retains only one ID for duplicate old gates. Preserve
    // every retained old identity, as required by the original cone contract,
    // and apply root remappings even when that root was not a hash entry.
    for (int nodeId = nPIs + 1; nodeId < nObjs; ++nodeId) {
        if (vOldRoot2NewRootLits[nodeId] != -1) {
            vFanin0New[nodeId] = dUtils::AigConst1;
            vFanin1New[nodeId] = vOldRoot2NewRootLits[nodeId];
        } else {
            int cone = vNode2ConeResynIdx[nodeId];
            if (cone == -1 || vSelectedSubgInd[cone] == -1) {
                vFanin0New[nodeId] = d_pFanin0[nodeId];
                vFanin1New[nodeId] = d_pFanin1[nodeId];
            }
        }
    }

    auto reorderStartTime = clock();
    auto [nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nLevelsNew] = reorder(
        vFanin0New, vFanin1New, pOuts, nPIs, nPOs, nObjs, nBufferLen
    );
    printf("Sequential reorder time: %.2lf secs\n", (clock() - reorderStartTime) / (double) CLOCKS_PER_SEC);

    hostFree(vNodesIndices);
    hostFree(vCutSizes);
    hostFree(vNumSaved);
    hostFree(vResynRoots);
    hostFree(vCuts);
    hostFree(vCutRanges);
    hostFree(vTruthRanges);
    hostFree(vTruths);
    hostFree(vTruthsNeg);
    hostFree(vTruthElem);
    hostFree(vNode2ConeResynIdx);
    hostFree(vSubgTable);
    hostFree(vSubgLinks);
    hostFree(vSubgLens);
    hostFree(pSubgTableNext);
    hostFree(vSelectedSubgInd);
    hostFree(vOldRoot2NewRootLits);
    hostFree(vReconstructedKeys);
    hostFree(vReconstructedIds);
    hostFree(vFanin0New);
    hostFree(vFanin1New);

    return {nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nLevelsNew};
}
