#include "serial_ops.h"
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <ctime>
#include <tuple>
#include <functional>
#include "common.h"
#include "aig_manager.h"
#include "hash_table.h"
#include "refactor.h"
#include "truth.cuh"
#include "strash.cuh"
#include "sop.cuh"
#include "print.cuh"

 int nNewObjs;

struct isNotSmallMffc {
     
    bool operator()(const serial::tuple<int, int> &e) const {
        return serial::get<0>(e) == -1 || serial::get<1>(e) >= 2;
    }
};

 int decrementRef(int rootId, int nodeId, int nPIs, int nMaxCutSize, int nMinLevel,
                            const int * pNumFanouts, const int * pLevels, 
                            int * vCutTable, int * vCutSizes, 
                            int * pTravSize, int * travIds, int * travRefs) {
    if (dUtils::AigIsPIConst(nodeId, nPIs) || pLevels[nodeId] <= nMinLevel) {
        
        int oldCutSize = vCutSizes[rootId];
        if (oldCutSize < nMaxCutSize) {
            
            for (int i = 0; i < oldCutSize; i++)
                if (vCutTable[rootId * CUT_TABLE_SIZE + i] == nodeId)
                    return 1;
            vCutTable[rootId * CUT_TABLE_SIZE + oldCutSize] = nodeId;
            vCutSizes[rootId]++;
            return 1;
        } else {
            
            vCutSizes[rootId] = -1;
            return -100;
        }
    }

    
    for (int i = 0; i < *pTravSize; i++)
        if (travIds[i] == nodeId)
            return --travRefs[i];
    assert(*pTravSize < STACK_SIZE);

    
    travIds[*pTravSize] = nodeId;
    travRefs[*pTravSize] = pNumFanouts[nodeId] - 1;
    (*pTravSize)++;
    return pNumFanouts[nodeId] - 1;
}

 void getMffcCut(const int * pFanin0, const int * pFanin1, 
                           const int * pNumFanouts, const int * pLevels, 
                           int * vCutTable, int * vCutSizes, int * vConeSizes,
                           int nNodes, int nPIs, int nMaxCutSize) {
    
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int stack[STACK_SIZE], travIds[STACK_SIZE], travRefs[STACK_SIZE];
    int stackTop, travSize, coneSize;
    int nodeId, rootId, faninId, nMinLevel;
    int fDecRet;

    for (; idx < nNodes; idx += nThreads) {
        stackTop = -1, travSize = 0, coneSize = 0;

        rootId = idx + nPIs + 1;
        stack[++stackTop] = rootId; 
        nMinLevel = max(0, pLevels[rootId] - 10);

        
        

        while (stackTop != -1) {
            nodeId = stack[stackTop--];
            coneSize++;
            

            
            faninId = dUtils::AigNodeID(pFanin1[nodeId]);
            
            fDecRet = decrementRef(rootId, faninId, nPIs, nMaxCutSize, nMinLevel, 
                                   pNumFanouts, pLevels, vCutTable, vCutSizes, 
                                   &travSize, travIds, travRefs);
            
            if (fDecRet == -100)
                break;             
            else if (fDecRet == 0)
                stack[++stackTop] = faninId;
            assert(stackTop < STACK_SIZE);

            faninId = dUtils::AigNodeID(pFanin0[nodeId]);
            
            fDecRet = decrementRef(rootId, faninId, nPIs, nMaxCutSize, nMinLevel, 
                                   pNumFanouts, pLevels, vCutTable, vCutSizes, 
                                   &travSize, travIds, travRefs);
            
            if (fDecRet == -100)
                break;
            else if (fDecRet == 0)
                stack[++stackTop] = faninId;
            assert(stackTop < STACK_SIZE);

            
        }

        if (vCutSizes[rootId] != -1) {
            
            for (int i = 0; i < travSize; i++) {
                assert(travRefs[i] >= 0);
                if (travRefs[i] == 0) continue;

                if (vCutSizes[rootId] < nMaxCutSize) {
                    
                    vCutTable[rootId * CUT_TABLE_SIZE + vCutSizes[rootId]] = travIds[i];
                    vCutSizes[rootId]++;
                } else {
                    
                    vCutSizes[rootId] = -1;
                    break;
                }
            }
            assert(vCutSizes[rootId] <= MAX_CUT_SIZE);
            
            vConeSizes[rootId] = coneSize;
        }

        
        
        
        
        
    }
}

 int decrementReconvRef(int rootId, int nodeId, const int * pNumFanouts, 
                                  const int * vCutTable, const int * vCutSizes, 
                                  int * pTravSize, int * travIds, int * travRefs) {
    
    for (int i = 0; i < vCutSizes[rootId]; i++)
        if (vCutTable[rootId * CUT_TABLE_SIZE + i] == nodeId)
            return 1;
    
    
    for (int i = 0; i < *pTravSize; i++)
        if (travIds[i] == nodeId)
            return --travRefs[i];
    assert(*pTravSize < STACK_SIZE);

    
    travIds[*pTravSize] = nodeId;
    travRefs[*pTravSize] = pNumFanouts[nodeId] - 1;
    (*pTravSize)++;
    return pNumFanouts[nodeId] - 1;
}

 void getReconvNumSaved(const int * pFanin0, const int * pFanin1, const int * pNumFanouts, 
                                  const int * vReconvInd, const int * vCutTable, const int * vCutSizes, 
                                  int * vNumSaved, int nReconv) {
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int stack[STACK_SIZE], travIds[STACK_SIZE], travRefs[STACK_SIZE];
    int stackTop, travSize, savedSize;
    int nodeId, rootId, faninId;

    for (; idx < nReconv; idx += nThreads) {
        rootId = vReconvInd[idx];
        stackTop = -1, travSize = 0, savedSize = 0;
        stack[++stackTop] = rootId;

        while (stackTop != -1) {
            nodeId = stack[stackTop--];
            savedSize++;

            
            faninId = dUtils::AigNodeID(pFanin1[nodeId]);
            if (decrementReconvRef(rootId, faninId, pNumFanouts, vCutTable, vCutSizes, 
                                   &travSize, travIds, travRefs) == 0) {
                assert(stackTop < STACK_SIZE);
                stack[++stackTop] = faninId;
            }

            faninId = dUtils::AigNodeID(pFanin0[nodeId]);
            if (decrementReconvRef(rootId, faninId, pNumFanouts, vCutTable, vCutSizes, 
                                   &travSize, travIds, travRefs) == 0) {
                assert(stackTop < STACK_SIZE);
                stack[++stackTop] = faninId;
            }
        }
        vNumSaved[rootId] = savedSize;
    }
}

 int getReconvCutIter(int rootId,
                                const int * pFanin0, const int * pFanin1, 
                                const int * pNumFanouts, const int * pLevels, 
                                int * visited, int * pVisitedSize,
                                int * vCutTable, int * vCutSizes, 
                                int nPIs, int nMaxCutSize, int nFanoutLimit) {
    int nodeId, faninId, bestId = -1, bestIdx = -1;
    int bestCost = 100, currCost;
    int fFanin0Visited, fFanin1Visited, fBestFanin0Visited = 0, fBestFanin1Visited = 0;

    
    for (int i = 0; i < vCutSizes[rootId]; i++) {
        nodeId = vCutTable[rootId * CUT_TABLE_SIZE + i];

        
        fFanin0Visited = fFanin1Visited = 0;
        if (dUtils::AigIsPIConst(nodeId, nPIs))
            currCost = 999;
        else {
            faninId = dUtils::AigNodeID(pFanin0[nodeId]);
            for (int j = 0; j < *pVisitedSize; j++)
                if (visited[j] == faninId) {
                    fFanin0Visited = 1;
                    break;
                }
            
            faninId = dUtils::AigNodeID(pFanin1[nodeId]);
            for (int j = 0; j < *pVisitedSize; j++)
                if (visited[j] == faninId) {
                    fFanin1Visited = 1;
                    break;
                }
            
            currCost = (1 - fFanin0Visited) + (1 - fFanin1Visited);
            if (currCost >= 2) {
                if (pNumFanouts[nodeId] > nFanoutLimit)
                    currCost = 999;
            }
        }

        
        if (bestCost > currCost || (bestCost == currCost && pLevels[nodeId] > pLevels[bestId])) {
            bestCost = currCost, bestId = nodeId, bestIdx = i;
            fBestFanin0Visited = fFanin0Visited, fBestFanin1Visited = fFanin1Visited;
        }
        if (bestCost == 0)
            break;
    }

    if (bestId == -1)
        return 0;
    assert(bestCost < 3);

    if (vCutSizes[rootId] - 1 + bestCost > nMaxCutSize)
        return 0;
    assert(dUtils::AigIsNode(bestId, nPIs));

    
    for (int i = bestIdx + 1; i < vCutSizes[rootId]; i++)
        vCutTable[rootId * CUT_TABLE_SIZE + i - 1] = vCutTable[rootId * CUT_TABLE_SIZE + i];
    vCutSizes[rootId]--;

    if (!fBestFanin0Visited) {
        assert(*pVisitedSize < STACK_SIZE);
        faninId = dUtils::AigNodeID(pFanin0[bestId]);
        vCutTable[rootId * CUT_TABLE_SIZE + (vCutSizes[rootId]++)] = faninId;
        visited[(*pVisitedSize)++] = faninId;
    }
    if (!fBestFanin1Visited) {
        assert(*pVisitedSize < STACK_SIZE);
        faninId = dUtils::AigNodeID(pFanin1[bestId]);
        vCutTable[rootId * CUT_TABLE_SIZE + (vCutSizes[rootId]++)] = faninId;
        visited[(*pVisitedSize)++] = faninId;
    }
    assert(vCutSizes[rootId] <= nMaxCutSize);
    return 1;
}

 void getReconvCut(const int * pFanin0, const int * pFanin1, 
                             const int * pNumFanouts, const int * pLevels, 
                             const int * vReconvInd, int * vCutTable, int * vCutSizes, 
                             int nReconv, int nPIs, int nMaxCutSize, int nFanoutLimit) {
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int visited[STACK_SIZE];
    int visitedSize;
    int rootId, faninId;

    for (; idx < nReconv; idx += nThreads) {
        visitedSize = 0;
        rootId = vReconvInd[idx];
        vCutSizes[rootId] = 0;

        
        visited[visitedSize++] = rootId;

        faninId = dUtils::AigNodeID(pFanin0[rootId]);
        vCutTable[rootId * CUT_TABLE_SIZE + (vCutSizes[rootId]++)] = faninId;
        visited[visitedSize++] = faninId;

        faninId = dUtils::AigNodeID(pFanin1[rootId]);
        vCutTable[rootId * CUT_TABLE_SIZE + (vCutSizes[rootId]++)] = faninId;
        visited[visitedSize++] = faninId;

        
        while (getReconvCutIter(rootId, pFanin0, pFanin1, pNumFanouts, pLevels, visited, &visitedSize,
                   vCutTable, vCutSizes, nPIs, nMaxCutSize, nFanoutLimit));
        assert(vCutSizes[rootId] <= nMaxCutSize);
    }
}

 void getTruthWordNums(const int * vResynInd, const int * vCutSizes, 
                                 int * vTruthRanges, int nResyn) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nResyn) {
        int nodeId = vResynInd[idx];
        assert(vCutSizes[nodeId] > 0);
        vTruthRanges[idx] = dUtils::TruthWordNum(vCutSizes[nodeId]);
    }
}


 void insertChoiceGraphs(const uint64 * vSubgTable, const int * vSubgLinks, const int * vSubgLens, 
                                   const int * vResynInd, const int * vCutTable, const int * vCutSizes, 
                                   uint64 * htKeys, uint32 * htValues, int htCapacity, int * vChoicesLit, 
                                   int nResyn, int nObjs, int nPIs, int * pnNewObjs) {
    
    int nThreads = workGroups.x * workWidth.x;
    int idx = workBlock.x * workWidth.x + workItem.x;
    int rootId, subgId, newId, fanin0Id, fanin1Id;
    int nCutSize, nSubgSize;
    int currRowIdx, columnPtr;
    int mapId[MAX_SUBG_SIZE]; 
    uint32 nodeId, realNewId;
    int lit0, lit1, lit2, lit3, fComp, temp;
    uint64 key;

    for (; idx < nResyn; idx += nThreads) {
        rootId = vResynInd[idx];
        nSubgSize = vSubgLens[idx];
        nCutSize = vCutSizes[rootId];

        assert(nSubgSize + nCutSize <= MAX_SUBG_SIZE);
        
        
        if (nSubgSize == 0)
            continue;

        for (int i = nCutSize; i < nCutSize + nSubgSize; i++)
            mapId[i] = -1;
        for (int i = 0; i < nCutSize; i++)
            mapId[i] = vCutTable[rootId * CUT_TABLE_SIZE + i];
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        

        
        if (nSubgSize == 1) {
            subgUtil::unbindAndNodeKeyFlag(vSubgTable[idx * SUBG_TABLE_SIZE], &lit0, &lit1, &fComp);
            
            if (lit0 == lit1) {
                fanin0Id = dUtils::AigNodeID(lit0); 
                assert(fanin0Id < nObjs);

                
                
                
                
                
                
                
                

                assert(fComp == dUtils::AigNodeIsComplement(lit0));
                vChoicesLit[idx] = lit0;
                continue;
            }
        }

        
        currRowIdx = idx, columnPtr = 0;
        for (int i = 0; i < nSubgSize; i++) {
            
            if (columnPtr == SUBG_TABLE_SIZE) {
                columnPtr = 0;
                currRowIdx = vSubgLinks[currRowIdx];
            }

            subgId = i + nCutSize; 
            subgUtil::unbindAndNodeKeyFlag(vSubgTable[currRowIdx * SUBG_TABLE_SIZE + (columnPtr++)], 
                                           &lit0, &lit1, &fComp);
            fanin0Id = dUtils::AigNodeID(lit0);
            fanin1Id = dUtils::AigNodeID(lit1);
            
            if (mapId[fanin0Id] == -1 || mapId[fanin1Id] == -1)
                continue;
            
            
            assert(lit0 <= lit1);
            lit2 = dUtils::AigNodeLitCond(mapId[fanin0Id], dUtils::AigNodeIsComplement(lit0));
            lit3 = dUtils::AigNodeLitCond(mapId[fanin1Id], dUtils::AigNodeIsComplement(lit1));
            if (lit2 > lit3)
                temp = lit2, lit2 = lit3, lit3 = temp;
            key = formAndNodeKey(lit2, lit3);
            nodeId = retrieve_single_volatile<uint64, uint32>(htKeys, htValues, key, htCapacity);
            
            if (nodeId != (HASHTABLE_EMPTY_VALUE<uint64, uint32>) && (int)nodeId > 0 && (int)nodeId < nObjs)
                mapId[subgId] = (int)nodeId;
            
        }

        if (mapId[nCutSize + nSubgSize - 1] != -1) {
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            if (mapId[nCutSize + nSubgSize - 1] != rootId) {
                assert(mapId[nCutSize + nSubgSize - 1] < nObjs);
                vChoicesLit[idx] = dUtils::AigNodeLitCond(mapId[nCutSize + nSubgSize - 1], fComp);
            }
            continue;
        }

        

        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        

        
        currRowIdx = idx, columnPtr = 0;
        for (int i = 0; i < nSubgSize; i++) {
            
            if (columnPtr == SUBG_TABLE_SIZE) {
                columnPtr = 0;
                currRowIdx = vSubgLinks[currRowIdx];
                assert(currRowIdx > 0);
            }

            subgUtil::unbindAndNodeKeyFlag(vSubgTable[currRowIdx * SUBG_TABLE_SIZE + (columnPtr++)], 
                                           &lit0, &lit1, &fComp);
            fanin0Id = dUtils::AigNodeID(lit0);
            fanin1Id = dUtils::AigNodeID(lit1);

            subgId = i + nCutSize;
            if (mapId[subgId] != -1)
                continue;
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            

            assert(mapId[fanin0Id] != -1 && mapId[fanin1Id] != -1);

            newId = sequentialAdd(pnNewObjs, 1);
            lit2 = dUtils::AigNodeLitCond(mapId[fanin0Id], dUtils::AigNodeIsComplement(lit0));
            lit3 = dUtils::AigNodeLitCond(mapId[fanin1Id], dUtils::AigNodeIsComplement(lit1));
            if (lit2 > lit3)
                temp = lit2, lit2 = lit3, lit3 = temp;
            key = formAndNodeKey(lit2, lit3);
            uint32 hashRet = insert_single_no_update_volatile<uint64, uint32>(htKeys, htValues, key, (uint32)newId, htCapacity);
            

             
            
            
            
            
            
            do {
                realNewId = retrieve_single_volatile<uint64, uint32>(htKeys, htValues, key, htCapacity);
                
                
            } while (realNewId == (HASHTABLE_EMPTY_VALUE<uint64, uint32>));
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            assert((int)realNewId >= nObjs);
            assert(realNewId != (HASHTABLE_EMPTY_VALUE<uint64, uint32>));

            
            mapId[subgId] = (int)realNewId;
            
            
            
            
            
            
            
            
        }
        
        assert(mapId[nCutSize + nSubgSize - 1] == (int)realNewId);
        vChoicesLit[idx] = dUtils::AigNodeLitCond((int)realNewId, fComp);
        
    }
}

 void unbindAllKeys(const uint64 * vReconstructedKeys, const uint32 * vReconstructedIds,
                              int * vFanin0New, int * vFanin1New, int nEntries, int nObjs, int nBufferLen) {
    
    int idx = workBlock.x * workWidth.x + workItem.x;
    
    if (idx == 0) {
        assert(*vReconstructedIds >= nObjs);
        assert(*(vReconstructedIds - 1) < nObjs);
    }
    if (idx < nEntries) {
        uint64 key = vReconstructedKeys[idx];
        uint32 lit0, lit1, nodeId;
        unbindAndNodeKeys(key, &lit0, &lit1);
        nodeId = vReconstructedIds[idx];
        assert(nodeId < nBufferLen);

        
        vFanin0New[nodeId - nObjs] = (int)lit0;
        vFanin1New[nodeId - nObjs] = (int)lit1;
    }
}

inline int isRedundantNode(int nodeId, int nPIs, const int * fanin0, const int * fanin1) {
    
    
    return nodeId > nPIs && fanin0[nodeId] == dUtils::AigConst1;
}

int topoSort(int nodeId, int nPIs, int * levels, const int * fanin0, const int * fanin1) {
    
    if(levels[nodeId] != -1)
        return levels[nodeId];
    if (isRedundantNode(nodeId, nPIs, fanin0, fanin1))
        return (levels[nodeId] = 
                topoSort(AigNodeID(fanin1[nodeId]), nPIs, levels, fanin0, fanin1));
    return (levels[nodeId] = 
            1 + max(
                topoSort(AigNodeID(fanin0[nodeId]), nPIs, levels, fanin0, fanin1),
                topoSort(AigNodeID(fanin1[nodeId]), nPIs, levels, fanin0, fanin1)
            ));
}

std::tuple<int, int *, int *, int *, int>
choiceReorder(int * vFanin0New, int * vFanin1New, int * vResynInd, int * vChoicesLit,
              int * vCutTable, int * vCutSizes, int * pNumFanouts, int * pOuts, 
              int nPIs, int nPOs, int nObjs, int nBufferLen, int nResyn, bool fUseZeros) {
    int nNodesNew, nObjsNew;
    int temp;

    
    int * vhFanin0, * vhFanin1, * vhResynInd, * vhChoicesLit, * vhCutTable, * vhCutSizes;
    int * vhDeleted, * vhNumFanouts;
    int * vhLevels, * vhNewInd;
    int * vhFanin0New, * vhFanin1New, * vhOutsNew;
    int * vhOldEquivChoices; 
    
    
    
    
    
    
    
    
    
    
    hostPinnedAlloc(&vhFanin0, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhFanin1, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhResynInd, nResyn * sizeof(int), 0);
    hostPinnedAlloc(&vhChoicesLit, nResyn * sizeof(int), 0);
    hostPinnedAlloc(&vhCutTable, nObjs * CUT_TABLE_SIZE * sizeof(int), 0);
    hostPinnedAlloc(&vhCutSizes, nObjs * sizeof(int), 0);
    hostPinnedAlloc(&vhDeleted, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhNumFanouts, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhLevels, nBufferLen * sizeof(int), 0);
    hostPinnedAlloc(&vhNewInd, nBufferLen * sizeof(int), 0);
    hostCopy(vhFanin0, vFanin0New, nBufferLen * sizeof(int), 0);
    hostCopy(vhFanin1, vFanin1New, nBufferLen * sizeof(int), 0);
    hostCopy(vhResynInd, vResynInd, nResyn * sizeof(int), 0);
    hostCopy(vhChoicesLit, vChoicesLit, nResyn * sizeof(int), 0);
    hostCopy(vhCutTable, vCutTable, nObjs * CUT_TABLE_SIZE * sizeof(int), 0);
    hostCopy(vhCutSizes, vCutSizes, nObjs * sizeof(int), 0);
    hostSynchronize();
    memset(vhDeleted, 0, nObjs * sizeof(int));
    memcpy(vhNumFanouts, pNumFanouts, nObjs * sizeof(int));

    vhOldEquivChoices = (int *) malloc(nObjs * sizeof(int));
    memset(vhOldEquivChoices, -1, nObjs * sizeof(int));

    printf("Allocated and copied data\n");
    
    

    
    
    
    
    
    
    
    
    
    
    

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    

    auto cpuSequentialStartTime = clock();

    
    for (int i = nObjs; i < nBufferLen; i++)
        vhDeleted[i] = 1, vhNumFanouts[i] = 0;
    
    std::function<int(int)> installNode = [&](int nodeId) {
        if (vhDeleted[nodeId]) {
            
            vhDeleted[nodeId] = 0;
            int cnt = !isRedundantNode(nodeId, nPIs, vhFanin0, vhFanin1);
            int fanin0Id = AigNodeID(vhFanin0[nodeId]);
            int fanin1Id = AigNodeID(vhFanin1[nodeId]);
            cnt += installNode(fanin0Id);
            cnt += installNode(fanin1Id);
            vhNumFanouts[fanin0Id]++;
            vhNumFanouts[fanin1Id]++;
            return cnt;
        } else
            return 0;
    };

    std::function<int(int)> deleteNode = [&](int nodeId) {
        if (nodeId <= nPIs) {
            
            
            return 0;
        }

        
        assert(vhDeleted[nodeId] == 0);
        int fanin0Id = AigNodeID(vhFanin0[nodeId]);
        int fanin1Id = AigNodeID(vhFanin1[nodeId]);
        vhNumFanouts[fanin0Id]--;
        vhNumFanouts[fanin1Id]--;
        
        int cnt = !isRedundantNode(nodeId, nPIs, vhFanin0, vhFanin1);
        if (vhNumFanouts[fanin0Id] == 0)
            cnt += deleteNode(fanin0Id);
        if (vhNumFanouts[fanin1Id] == 0)
            cnt += deleteNode(fanin1Id);
        vhDeleted[nodeId] = 1;
        return cnt;
    };

    int nReplaced = 0;
    
    for (int i = nResyn - 1; i >= 0; i--) {
        int nodeId = vhResynInd[i];
        int choiceLit = vhChoicesLit[i];
        if (vhDeleted[nodeId]) continue;
        
        
        if (choiceLit == -1) continue;

        int choiceId = AigNodeID(choiceLit);
        
        int cutIntegrity = 1;
        for (int j = 0; j < vhCutSizes[nodeId]; j++)
            if (vhDeleted[vhCutTable[nodeId * CUT_TABLE_SIZE + j]]) {
                cutIntegrity = 0;
                break;
            }
        if (!cutIntegrity) continue;
        
        
        

        int nAdded, nSaved;
        if (choiceId < nObjs) {
            
            
            
            
            if (vhDeleted[choiceId])
                continue;
            if (vhOldEquivChoices[choiceId] == nodeId) {
                
                printf("Detected a pair of recurrent old choice nodes (%d, %d), skip %d\n", choiceId, nodeId, nodeId);
                continue;
            }
            nAdded = 0;
        } else {
            nAdded = installNode(choiceId);
            
        }
        vhNumFanouts[choiceId]++;
        nSaved = deleteNode(nodeId);
        vhNumFanouts[choiceId]--;
        assert(!vhDeleted[choiceId]);
        

        if (nSaved - nAdded > 0 || (nSaved == nAdded && fUseZeros)) {
            
            
            
            vhDeleted[nodeId] = 0;
            vhFanin0[nodeId] = dUtils::AigConst1;
            vhFanin1[nodeId] = choiceLit;
            vhNumFanouts[AigNodeID(dUtils::AigConst1)]++;
            vhNumFanouts[choiceId]++;
            nReplaced++;
            
            
            if (choiceId < nObjs) {
                vhOldEquivChoices[nodeId] = choiceId;
            }
        } else {
            
            installNode(nodeId);

            assert(vhNumFanouts[choiceId] == 0);
            vhNumFanouts[nodeId]++;
            deleteNode(choiceId);
            vhNumFanouts[nodeId]--;
            
        }
        
        assert(!vhDeleted[nodeId]);
        
    }
    printf("Total number of replaced cones: %d, resyned cones: %d\n", nReplaced, nResyn);
    

    
    
    memset(vhLevels, -1, nBufferLen * sizeof(int));
    for (int i = 0; i <= nPIs; i++)
        vhLevels[i] = 0;
    for (int i = nPIs + 1; i < nBufferLen; i++)
        if (!vhDeleted[i]) {
            
            topoSort(i, nPIs, vhLevels, vhFanin0, vhFanin1);
        }

    
    int nMaxLevel = 0;
    std::vector<int> vLevelNodesCount(1, 0);
    for (int i = nPIs + 1; i < nBufferLen; i++)
        if (!vhDeleted[i] && !isRedundantNode(i, nPIs, vhFanin0, vhFanin1)) {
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
        if (!vhDeleted[i] && !isRedundantNode(i, nPIs, vhFanin0, vhFanin1))
            vhNewInd[i] = (--vLevelNodesCount[vhLevels[i]]) + nPIs + 1;
    
    for (int i = 0; i <= nPIs; i++)
        vhNewInd[i] = i;
            
    
    vhFanin0New = (int *) malloc(nObjsNew * sizeof(int));
    vhFanin1New = (int *) malloc(nObjsNew * sizeof(int));
    vhOutsNew = (int *) malloc(nPOs * sizeof(int));
    memset(vhFanin0New, -1, nObjsNew * sizeof(int));
    memset(vhFanin1New, -1, nObjsNew * sizeof(int));

    for (int i = nPIs + 1; i < nBufferLen; i++)
        if (!vhDeleted[i] && !isRedundantNode(i, nPIs, vhFanin0, vhFanin1)) {
            assert(vhFanin0New[vhNewInd[i]] == -1 && vhFanin1New[vhNewInd[i]] == -1);
            
            int lit, propLit;
            if (isRedundantNode(AigNodeID(vhFanin0[i]), nPIs, vhFanin0, vhFanin1)) {
                propLit = vhFanin1[AigNodeID(vhFanin0[i])]; 
                propLit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(propLit)], AigNodeIsComplement(propLit));
                lit = dUtils::AigNodeNotCond(propLit, AigNodeIsComplement(vhFanin0[i]));
            } else
                lit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(vhFanin0[i])], 
                                             AigNodeIsComplement(vhFanin0[i]));
            vhFanin0New[vhNewInd[i]] = lit;

            if (isRedundantNode(AigNodeID(vhFanin1[i]), nPIs, vhFanin0, vhFanin1)) {
                propLit = vhFanin1[AigNodeID(vhFanin1[i])]; 
                propLit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(propLit)], AigNodeIsComplement(propLit));
                lit = dUtils::AigNodeNotCond(propLit, AigNodeIsComplement(vhFanin1[i]));
            } else
                lit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(vhFanin1[i])], 
                                             AigNodeIsComplement(vhFanin1[i]));
            vhFanin1New[vhNewInd[i]] = lit;

            if (vhFanin0New[vhNewInd[i]] > vhFanin1New[vhNewInd[i]]) {
                temp = vhFanin0New[vhNewInd[i]];
                vhFanin0New[vhNewInd[i]] = vhFanin1New[vhNewInd[i]];
                vhFanin1New[vhNewInd[i]] = temp;
            }
        }
    
    
    
    
    
    
    
    
    
    
    
    
    
    

    
    for (int i = 0; i < nPOs; i++) {
        int oldId = AigNodeID(pOuts[i]);
        int lit, propLit;
        assert(!vhDeleted[oldId]);

        if (isRedundantNode(oldId, nPIs, vhFanin0, vhFanin1)) {
            
            propLit = vhFanin1[oldId];
            propLit = dUtils::AigNodeLitCond(vhNewInd[AigNodeID(propLit)], AigNodeIsComplement(propLit));
            lit = dUtils::AigNodeNotCond(propLit, AigNodeIsComplement(pOuts[i]));
        } else
            lit = dUtils::AigNodeLitCond(vhNewInd[oldId], AigNodeIsComplement(pOuts[i]));
        
        vhOutsNew[i] = lit;
    }
    printf("Reordered network new nObjs: %d, original nObjs: %d\n", nObjsNew, nObjs);
    printf(" ** CPU sequential time: %.2lf sec\n", (clock() - cpuSequentialStartTime) / (double) CLOCKS_PER_SEC);

    
    
    
    
    
    
    
    
    
    
    hostFree(vhFanin0);
    hostFree(vhFanin1);
    hostFree(vhResynInd);
    hostFree(vhChoicesLit);
    hostFree(vhCutTable);
    hostFree(vhCutSizes);
    hostFree(vhDeleted);
    hostFree(vhNumFanouts);
    hostFree(vhLevels);
    hostFree(vhNewInd);
    free(vhOldEquivChoices);

    return {nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nMaxLevel};
}

std::tuple<int, int *, int *, int *, int> 
refactorPerform(bool fUseZeros, int cutSize,
                int nObjs, int nPIs, int nPOs, int nNodes, 
                const int * d_pFanin0, const int * d_pFanin1, const int * d_pOuts, 
                const int * d_pNumFanouts, const int * d_pLevel, 
                int * pOuts, int * pNumFanouts) {
    auto startTime = clock();

    int * vCutTable, * vCutSizes, * vNumSaved;
    int * vIdxSeq;
    int * vResynInd, * vReconvInd;
    int * vTruthRanges;
    unsigned * vTruth, * vTruthElem;
    uint64 * vSubgTable;
    int * vSubgLinks, * vSubgLens, * pSubgTableNext;
    int * vChoicesLit;
    int * vFanin0New, * vFanin1New;
    uint64 * vReconstructedKeys;
    uint32 * vReconstructedIds;

    hostAlloc(&vCutTable, nObjs * CUT_TABLE_SIZE * sizeof(int));
    hostAlloc(&vCutSizes, nObjs * sizeof(int));
    hostAlloc(&vNumSaved, nObjs * sizeof(int));
    hostSet(vCutSizes, 0, nObjs * sizeof(int));

    hostAlloc(&vIdxSeq, nObjs * sizeof(int));
    hostAlloc(&vResynInd, nObjs * sizeof(int));

    
    

    
    launch(NUM_BLOCKS(nNodes, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { getMffcCut(
        d_pFanin0, d_pFanin1, d_pNumFanouts, d_pLevel, 
        vCutTable, vCutSizes, vNumSaved, nNodes, nPIs, cutSize
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    
    
    
    

    
    serial::sequence(serial::device, vIdxSeq, vIdxSeq + nObjs);
    int * pResynIndEnd = serial::copy_if(
        serial::device, 
        vIdxSeq + nPIs + 1, vIdxSeq + nObjs, 
        serial::make_zip_iterator(serial::make_tuple(vCutSizes + nPIs + 1, vNumSaved + nPIs + 1)),
        vResynInd,
        isNotSmallMffc()
    );
    hostSynchronize();
    int nResyn = pResynIndEnd - vResynInd;
    printf("Num to resyn: %d\n", nResyn);
    if (nResyn == 0) {
        hostFree(vCutTable);
        hostFree(vCutSizes);
        hostFree(vNumSaved);
        hostFree(vIdxSeq);
        hostFree(vResynInd);
        return {-1, NULL, NULL, NULL, -1};
    }

    
    hostAlloc(&vReconvInd, nResyn * sizeof(int));
    int * pReconvIndEnd = serial::copy_if(
        serial::device, 
        vIdxSeq + nPIs + 1, vIdxSeq + nObjs, 
        vCutSizes + nPIs + 1, 
        vReconvInd,
        dUtils::isMinusOne<int>()
    );
    hostSynchronize();
    int nReconv = pReconvIndEnd - vReconvInd;
    printf("Num to compute reconv: %d\n", nReconv);
    assert(nReconv <= nResyn);

    
    if (nReconv > 0) {
        launch(NUM_BLOCKS(nReconv, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { getReconvCut(
            d_pFanin0, d_pFanin1, d_pNumFanouts, d_pLevel, 
            vReconvInd, vCutTable, vCutSizes, nReconv, nPIs, cutSize, 50
        ); });
        gpuErrchk( hostLastError() );
        gpuErrchk( hostSynchronize() );

        
        launch(NUM_BLOCKS(nReconv, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { getReconvNumSaved(
            d_pFanin0, d_pFanin1, d_pNumFanouts, 
            vReconvInd, vCutTable, vCutSizes, vNumSaved, nReconv
        ); });
        gpuErrchk( hostLastError() );
        gpuErrchk( hostSynchronize() );
        
        
        
        
    }
    
    
    hostAlloc(&vTruthRanges, nResyn * sizeof(int));
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { getTruthWordNums(
        vResynInd, vCutSizes, vTruthRanges, nResyn); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    serial::inclusive_scan(serial::device, vTruthRanges, vTruthRanges + nResyn, vTruthRanges);
    hostSynchronize();

    int nTruthTableLen = -1;
    hostCopy(&nTruthTableLen, &vTruthRanges[nResyn - 1], sizeof(int), 0);
    hostSynchronize();
    printf("Truth table len: %d\n", nTruthTableLen);
    hostAlloc(&vTruth, nTruthTableLen * sizeof(unsigned));
    hostAlloc(&vTruthElem, cutSize * dUtils::TruthWordNum(cutSize) * sizeof(unsigned));

    
    
    
    
    
    

    
    launch(1, 1, [&] { Aig::getElemTruthTable(vTruthElem, cutSize); });
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { Aig::getCutTruthTable<CUT_TABLE_SIZE, STACK_SIZE>(
    
        d_pFanin0, d_pFanin1, vNumSaved, vResynInd, vCutTable, vCutSizes, 
        vTruth, vTruthRanges, vTruthElem, nResyn, nPIs, cutSize
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    printf("Computed cut truth tables\n");


    

    HashTable<uint64, uint32> hashTable((int)(nObjs / HT_LOAD_FACTOR));
    uint64 * htKeys = hashTable.get_keys_storage();
    uint32 * htValues = hashTable.get_values_storage();
    int htCapacity = hashTable.get_capacity();

    launch(NUM_BLOCKS(nNodes, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { Aig::buildHashTable(
        d_pFanin0, d_pFanin1, htKeys, htValues, htCapacity, nNodes, nPIs); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    printf("Built initial hash table\n");

    
    
    
    hostAlloc(&vSubgTable, 2 * nResyn * SUBG_TABLE_SIZE * sizeof(uint64));
    hostAlloc(&vSubgLinks, 2 * nResyn * sizeof(int));
    hostAlloc(&vSubgLens, nResyn * sizeof(int));
    hostAlloc(&pSubgTableNext, sizeof(int));
    hostSet(vSubgLinks, -1, 2 * nResyn * sizeof(int));
    hostSet(vSubgLens, -1, nResyn * sizeof(int));
    hostCopy(pSubgTableNext, &nResyn, sizeof(int), 0);
    hostSynchronize();

    
    printf("Start resyn\n");
    auto resynStartTime = clock();
    
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { resynCut(
        vResynInd, vCutTable, vCutSizes, vNumSaved, 
        htKeys, htValues, htCapacity, d_pLevel, 
        vSubgTable, vSubgLinks, vSubgLens, pSubgTableNext,
        vTruth, vTruthRanges, vTruthElem, cutSize, nResyn
    ); });
    gpuChkStackOverflow( hostLastError() );
    gpuErrchk( hostSynchronize() );
    printf("Finished resyn, time = %.2lf secs\n", (clock() - resynStartTime) / (double) CLOCKS_PER_SEC);


    

    
    
    
    printf("Starting insert chioce graphs ...\n");
    auto insertSubgStartTime = clock();
    nNewObjs = nObjs;
    hostAlloc(&vChoicesLit, nResyn * sizeof(int));
    hostSet(vChoicesLit, -1, nResyn * sizeof(int));
    
    launch(NUM_BLOCKS(nResyn, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { insertChoiceGraphs(
        vSubgTable, vSubgLinks, vSubgLens, vResynInd, vCutTable, vCutSizes, 
        htKeys, htValues, htCapacity, vChoicesLit, nResyn, nObjs, nPIs, &nNewObjs
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    printf("Finished insert chioce graphs, obj counter increased to %d, time = %.2lf secs\n", nNewObjs, 
           (clock() - insertSubgStartTime) / (double) CLOCKS_PER_SEC);
    
    
    hostFree(vTruth);
    hostFree(vTruthRanges);
    hostFree(vTruthElem);
    hostFree(vSubgTable);
    hostFree(vSubgLinks);
    hostFree(vSubgLens);
    hostFree(pSubgTableNext);

    hostAlloc(&vReconstructedKeys, nNewObjs * sizeof(uint64));
    hostAlloc(&vReconstructedIds, nNewObjs * sizeof(uint32));

    hostAlloc(&vFanin0New, nNewObjs * sizeof(int));
    hostAlloc(&vFanin1New, nNewObjs * sizeof(int));
    hostSet(vFanin0New + nObjs, -1, (nNewObjs - nObjs) * sizeof(int));
    hostSet(vFanin1New + nObjs, -1, (nNewObjs - nObjs) * sizeof(int));
    
    hostCopy(vFanin0New, d_pFanin0, nObjs * sizeof(int), 0);
    hostCopy(vFanin1New, d_pFanin1, nObjs * sizeof(int), 0);
    hostSynchronize();
    
    
    int nBufferLen = nNewObjs;
    auto dumpHashtableStartTime = clock();
    nNewObjs = hashTable.retrieve_all(vReconstructedKeys, vReconstructedIds, nNewObjs, 1);
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    // Existing duplicate gates share one hash entry. Locate the boundary by
    // node ID instead of assuming every old gate contributes a unique key.
    int nOldEntries = std::lower_bound(vReconstructedIds,
        vReconstructedIds + nNewObjs, static_cast<uint32>(nObjs)) - vReconstructedIds;
    printf("Finished retrieval from hashtable, original nNodes = %d, new nNodes = %d\n", nNodes, nNewObjs);

    
    launch(NUM_BLOCKS(nNewObjs - nOldEntries, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { unbindAllKeys(
        vReconstructedKeys + nOldEntries, vReconstructedIds + nOldEntries, 
        vFanin0New + nObjs, vFanin1New + nObjs, nNewObjs - nOldEntries, nObjs, nBufferLen
    ); });
    gpuErrchk( hostLastError() );
    gpuErrchk( hostSynchronize() );
    printf("Finished dumping hashtable and unbind keys, time = %.2lf secs\n", 
           (clock() - dumpHashtableStartTime) / (double) CLOCKS_PER_SEC);


    
    printf("Start sequential choice and reorder\n");
    auto reorderStartTime = clock();
    auto [nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nLevelsNew] = choiceReorder(
        vFanin0New, vFanin1New, vResynInd, vChoicesLit, vCutTable, vCutSizes, 
        pNumFanouts, pOuts, nPIs, nPOs, nObjs, nBufferLen, nResyn, fUseZeros
    );
    printf("Finished sequential choice and reorder, time = %.2lf secs\n", (clock() - reorderStartTime) / (double) CLOCKS_PER_SEC);

    hostFree(vCutTable);
    hostFree(vCutSizes);
    hostFree(vNumSaved);
    hostFree(vIdxSeq);
    hostFree(vResynInd);
    hostFree(vReconvInd);
    hostFree(vChoicesLit);
    hostFree(vFanin0New);
    hostFree(vFanin1New);
    hostFree(vReconstructedKeys);
    hostFree(vReconstructedIds);

    printf("-- Overall runtime: %.2lf secs\n", (clock() - startTime) / (double) CLOCKS_PER_SEC);

    return {nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nLevelsNew};
}

void updateLevel(int * pLevel, int * pFanin0, int * pFanin1, int nObjs, int nPIs) {
    size_t fanin0Idx, fanin1Idx;
    
    for (int i = 0; i <= nPIs; i++)
        pLevel[i] = 0;
    for (int i = nPIs + 1; i < nObjs; i++) {
        fanin0Idx = (size_t)(pFanin0[i] >> 1);
        fanin1Idx = (size_t)(pFanin1[i] >> 1);
        assert(fanin0Idx < i && fanin1Idx < i);

        pLevel[i] = 1 + max(pLevel[fanin0Idx], pLevel[fanin1Idx]);
    }
}

void AIGMan::refactor(bool fAlgMFFC, bool fUseZeros, int cutSize) {
    bool fDeduplicate = false;

    if (fUseZeros)
        printf("refactor: use zeros activated!\n");
    
    if (fAlgMFFC)
        printf("refactor: perform MFFC covering algorithm\n");

    if (cutSize > MAX_CUT_SIZE) {
        printf("refactor: maximum cut size is %d!\n", MAX_CUT_SIZE);
        return;
    }
    if (cutSize != 12)
        printf("refactor: cut size updated to %d\n", cutSize);
    
    if (!aigCreated) {
        printf("refactor: AIG is null! \n");
        return;
    }

clock_t startFullTime = clock();

    
    if (deviceAllocated) {
        toHost();
        clearDevice();
    }
    
    pLevel = (int *) malloc(nObjs * sizeof(int));
    updateLevel(pLevel, pFanin0, pFanin1, nObjs, nPIs);
    
    hostAlloc(&d_pLevel, nObjs * sizeof(int));
    hostCopy(d_pLevel, pLevel, nObjs * sizeof(int), 0);
    toDevice();

    

    int nObjsNew, nLevelsNew;
    int * vhFanin0New, * vhFanin1New, * vhOutsNew;
clock_t startAlgTime = clock();
    if (fAlgMFFC) {
        std::tie(nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nLevelsNew) = refactorMFFCPerform(
            fUseZeros, cutSize, nObjs, nPIs, nPOs, nNodes, 
            d_pFanin0, d_pFanin1, d_pOuts, d_pNumFanouts, d_pLevel, pOuts, pNumFanouts);
    } else {
        std::tie(nObjsNew, vhFanin0New, vhFanin1New, vhOutsNew, nLevelsNew) = refactorPerform(
            fUseZeros, cutSize, nObjs, nPIs, nPOs, nNodes, 
            d_pFanin0, d_pFanin1, d_pOuts, d_pNumFanouts, d_pLevel, pOuts, pNumFanouts);
    }
    nLevels = nLevelsNew;
prevAlgTime = clock() - startAlgTime;
totalAlgTime += prevAlgTime;


    
    clearDevice();
    hostFree(d_pLevel);
    free(pLevel);
    hostSynchronize();

    

    if (nObjsNew == -1) {
        
        printf("input AIG is not changed, since no cut meets the resyn requirements\n");
        return;
    }

    
    nObjs = nObjsNew;
    nNodes = nObjsNew - nPIs - 1;
    free(pFanin0);
    free(pFanin1);
    free(pOuts);
    free(pNumFanouts);
    pFanin0 = vhFanin0New;
    pFanin1 = vhFanin1New;
    pOuts = vhOutsNew;

    pNumFanouts = (int *) calloc(nObjs, sizeof(int));

    
    for (int i = 0; i < nNodes; i++) {
        
        size_t thisIdx = (size_t)(i + 1 + nPIs);

        ++pNumFanouts[AigNodeID(pFanin0[thisIdx])];
        ++pNumFanouts[AigNodeID(pFanin1[thisIdx])];
    }
    for (int i = 0; i < nPOs; ++i)
        ++pNumFanouts[AigNodeID(pOuts[i])];

    if (fDeduplicate) {
        int * vFanin0New, * vFanin1New, * vOutsNew, * vNumFanoutsNew;
        int levelCount;
        toDevice();
        std::tie(nObjsNew, vFanin0New, vFanin1New, vOutsNew, vNumFanoutsNew, levelCount) = Aig::strash(
            d_pFanin0, d_pFanin1, d_pOuts, d_pNumFanouts, nObjs, nPIs, nPOs
        );

        nObjs = nObjsNew;
        nNodes = nObjsNew - nPIs - 1;
        nLevels = levelCount;
        hostCopy(d_pnObjs, &nObjs, sizeof(int), 0);
        hostCopy(d_pnNodes, &nNodes, sizeof(int), 0);
        hostFree(d_pFanin0);
        hostFree(d_pFanin1);
        hostFree(d_pOuts);
        hostFree(d_pNumFanouts);
        d_pFanin0 = vFanin0New;
        d_pFanin1 = vFanin1New;
        d_pOuts = vOutsNew;
        d_pNumFanouts = vNumFanoutsNew;

        assert(deviceAllocated); 
    } else {
        assert(!deviceAllocated); 
    }

    prevCmdRewrite = 0;
prevFullTime = clock() - startFullTime;
totalFullTime += prevFullTime;
}
