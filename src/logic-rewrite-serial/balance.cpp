#include "serial_ops.h"
#include <vector>
#include <unordered_map>
#include <tuple>
#include "common.h"
#include "hash_table.h"
#include "balance.h"

const int MAX_LOCAL_COVER_SIZE = 1024;
const int DFS_COVER_STACK_SIZE = 128;
const int COVER_TABLE_NUM_COLS = 4;
const double HT_LOAD_FACTOR = 0.5;


 int isEnd;


#ifdef DEBUG
 void printLevelInfo(int * vNodes, int * vNodesFilter, int levelCount, int len, int nPIs, int nPOs);
void printLevelFilterStats(int * vNodesFilter, int levelCount, int len);
 void printArray(const int * array, const int len);
void printResults(const int * resultFanin0, const int * resultFanin1, const int * resultNumFanouts, const int * resultPOs,
                  const int len, const int nPIs, const int nPOs);
 void printLocalReconstructArray(int * vLocalReconstructArrays, int * vLocalReconstructLens, 
                                           const int * vGatheredReadyCovers, const int nReadyCovers,
                                           const int maxCoverLen, int nPIs, int nPOs);
 void printCoverTable(const int * vCoverTable, const int * vCoverTableLinks, const int * vCoverTableLens);
#endif

 void checkCoverTravEnd(int * isEnd, int * vInputs, int * vInputsFilter, 
                                  int * vCanonTable, const int nPIs, const int arrayLen) {
    



    
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < arrayLen) {
        int thisLit = vInputs[idx];
        int nodeId = dUtils::AigNodeID(thisLit);
        int nodeIsComplement = dUtils::AigNodeIsComplement(thisLit);

        
        vInputs[idx] = nodeId;

        if (dUtils::AigIsNode(nodeId, nPIs)) {
            
            *isEnd = 0;
            
            vInputsFilter[idx] = 1;

            
            
            
            int old = sequentialCAS(&vCanonTable[nodeId], 0, idx + 1);
            if (old > 0) {
                
                vInputsFilter[idx] = -old;
            }
            
        } else {
            
            vInputsFilter[idx] = 0;
        }
    }
}









 uint32 retrieveAndNode(int lit1, int lit2,
                                  const uint64 * htReconstructKeys, const uint32 * htReconstructValues, const int htReconstructCapacity) {
    
    
    
    
    uint32 trivialResult = checkTrivialAndCases(lit1, lit2);
    if (trivialResult != HASHTABLE_EMPTY_VALUE<uint64, uint32>)
        return trivialResult;
    
    
    if (lit1 > lit2) {
        int temp;
        temp = lit1;
        lit1 = lit2;
        lit2 = temp;
    }
    uint64 key = formAndNodeKey(lit1, lit2);

    
    uint32 value = retrieve_single<uint64, uint32>(htReconstructKeys, htReconstructValues, key, htReconstructCapacity);
    
    if (value != HASHTABLE_EMPTY_VALUE<uint64, uint32>)
        value = value << 1;

    
    return value;
}

 void prepareDataToInsert(int * vLocalReconstructArrays, int * vLocalReconstructLevels, int * vLocalReconstructLens, 
                                    uint64 * vStepNodeKeys, uint32 * vStepNodeValues, int * vStepNodeMask, uint32 * vStepNodeLevels,
                                    const uint64 * htReconstructKeys, const uint32 * htReconstructValues, const int htReconstructCapacity,
                                    const uint32 * htLevelKeys, const uint32 * htLevelValues, const int htLevelCapacity,
                                    const int newIdCounter, const int nReadyCovers, const int nPIs, const int nPOs, const int maxCoverLen) {
    







    

    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nReadyCovers) {
        int length = vLocalReconstructLens[idx];
        int localArrayStartIdx = idx * maxCoverLen;
        assert(length >= 0);

        if (length <= 1) {
            
            vStepNodeMask[idx] = 0; 
            return;
        }

        
        int lit1 = vLocalReconstructArrays[localArrayStartIdx + length - 1];
        int lit2 = vLocalReconstructArrays[localArrayStartIdx + length - 2];
        int lv1 = vLocalReconstructLevels[localArrayStartIdx + length - 1];
        int lv2 = vLocalReconstructLevels[localArrayStartIdx + length - 2];
        vLocalReconstructLens[idx] -= 2;

        
        
        uint32 retrieveRes = retrieveAndNode(lit1, lit2, htReconstructKeys, htReconstructValues, htReconstructCapacity);
        if (retrieveRes != HASHTABLE_EMPTY_VALUE<uint64, uint32>) {
            
            

            
            vStepNodeMask[idx] = 2; 
            vStepNodeValues[idx] = retrieveRes; 

            
            int retrievedId = dUtils::AigNodeID(retrieveRes);
            if (dUtils::AigIsNode(retrievedId, nPIs)) {
                retrieveRes = retrieve_single<uint32, uint32>( 
                    htLevelKeys, htLevelValues, (uint32)retrievedId, htLevelCapacity
                );
            } else {
                retrieveRes = 0; 
            }
            assert(retrieveRes != (HASHTABLE_EMPTY_VALUE<uint32, uint32>));

            vStepNodeLevels[idx] = retrieveRes;
            return;
        }

        
        if (lit1 > lit2) {
            int temp;
            temp = lit1, lit1 = lit2, lit2 = temp;
        }
        
        vStepNodeMask[idx] = 1; 
        vStepNodeKeys[idx] = formAndNodeKey(lit1, lit2);
        vStepNodeValues[idx] = (uint32)(newIdCounter + idx); 
        vStepNodeLevels[idx] = (uint32)max(lv1, lv2) + 1;
    }
}


 void sharedNodeDrivenPermute(int * vLocalReconstructArrays, int * vLocalReconstructLevels, int * vLocalReconstructLens, 
                                        const uint64 * htReconstructKeys, const uint32 * htReconstructValues, const int htReconstructCapacity,
                                        const int nReadyCovers, const int maxCoverLen) {
    
    
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nReadyCovers) {
        int leftMostIdx, rightBoundIdx;
        int length = vLocalReconstructLens[idx];
        int localArrayStartIdx = idx * maxCoverLen;
        int borderLevel, currLevel;

        if (length <= 1)
            return;

        

        if (length < 3) {
            leftMostIdx = 0;
        } else {
            leftMostIdx = length - 2;
            borderLevel = vLocalReconstructLevels[localArrayStartIdx + leftMostIdx];

            for (leftMostIdx--; leftMostIdx >= 0; leftMostIdx--) {
                currLevel = vLocalReconstructLevels[localArrayStartIdx + leftMostIdx];
                if (currLevel != borderLevel)
                    break;
            }
            leftMostIdx++;
            assert(vLocalReconstructLevels[localArrayStartIdx + leftMostIdx] == borderLevel);
        }

        
        rightBoundIdx = length - 2;
        assert(leftMostIdx <= rightBoundIdx);
        if (leftMostIdx < rightBoundIdx) {
            int i, lit1, lit2, lit3;
            lit1 = vLocalReconstructArrays[localArrayStartIdx + rightBoundIdx + 1];
            lit2 = vLocalReconstructArrays[localArrayStartIdx + rightBoundIdx];

            for (i = rightBoundIdx; i >= leftMostIdx; i--) {
                lit3 = vLocalReconstructArrays[localArrayStartIdx + i];
                if (
                    retrieveAndNode(lit1, lit3, htReconstructKeys, htReconstructValues, htReconstructCapacity) 
                    != HASHTABLE_EMPTY_VALUE<uint64, uint32>
                ) {
                    if (lit3 != lit2) {
                        int tempLevel;
                        vLocalReconstructArrays[localArrayStartIdx + i] = lit2;
                        vLocalReconstructArrays[localArrayStartIdx + rightBoundIdx] = lit3;

                        tempLevel = vLocalReconstructLevels[localArrayStartIdx + i];
                        vLocalReconstructLevels[localArrayStartIdx + i] = vLocalReconstructLevels[localArrayStartIdx + rightBoundIdx];
                        vLocalReconstructLevels[localArrayStartIdx + rightBoundIdx] = tempLevel;
                    }
                    break;
                }
            }
        }
    }
}

void getTopTwoNodes(int * vLocalReconstructArrays, int * vLocalReconstructLevels, int * vLocalReconstructLens, 
                    const uint64 * htReconstructKeys, const uint32 * htReconstructValues, const int htReconstructCapacity, 
                    const uint32 * htLevelKeys, const uint32 * htLevelValues, const int htLevelCapacity,
                    uint64 * vStepNodeKeys, uint32 * vStepNodeValues, int * vStepNodeMask, uint32 * vStepNodeLevels,
                    const int newIdCounter, const int nReadyCovers, const int nPIs, const int nPOs, const int maxCoverLen) {
    
    
    
    launch(NUM_BLOCKS(nReadyCovers, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { sharedNodeDrivenPermute(
        vLocalReconstructArrays, vLocalReconstructLevels, vLocalReconstructLens, 
        htReconstructKeys, htReconstructValues, htReconstructCapacity, nReadyCovers, maxCoverLen
    ); });
    hostSynchronize();
    launch(NUM_BLOCKS(nReadyCovers, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { prepareDataToInsert(
        vLocalReconstructArrays, vLocalReconstructLevels, vLocalReconstructLens, 
        vStepNodeKeys, vStepNodeValues, vStepNodeMask, vStepNodeLevels, 
        htReconstructKeys, htReconstructValues, htReconstructCapacity, 
        htLevelKeys, htLevelValues, htLevelCapacity, newIdCounter, nReadyCovers, nPIs, nPOs, maxCoverLen
    ); });
    hostSynchronize();

}

 void prepareReconstructArrays(const int * vGatheredReadyCovers, const int * vNodeCoverIdMapping, 
                                         const int * vCoverNodeIdMapping, const int * vCoverNodeNewLitMapping, 
                                         const int * vCoverTable, const int * vCoverTableLinks, const int * vCoverTableLens, 
                                         const uint32 * htLevelKeys, const uint32 * htLevelValues, const int htLevelCapacity,
                                         int * vLocalReconstructArrays, int * vLocalReconstructLevels, int * vLocalReconstructLens, 
                                         const int nReadyCovers, const int nPIs, const int maxCoverLen,
                                         const int sortDecId) {
    
    
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nReadyCovers) {
        
        
        int oldOutputNodeId = vGatheredReadyCovers[idx];
        int currRowIdx = oldOutputNodeId;
        int columnPtr = 0;
        int length = vCoverTableLens[oldOutputNodeId];
        int currInputLit, currInputOldId, currInputNewLit, currInputNewId;
        int localArrayStartIdx = idx * maxCoverLen;
        assert(length <= maxCoverLen);

        
        

        vLocalReconstructLens[idx] = length;
        if (length == 0) return;

        
        
        serial::default_random_engine rng(idx);
        


        for (int i = 0; i < length; i++) {
            

            
            if (columnPtr == COVER_TABLE_NUM_COLS) {
                columnPtr = 0;
                currRowIdx = vCoverTableLinks[currRowIdx];
            }
            currInputLit = vCoverTable[currRowIdx * COVER_TABLE_NUM_COLS + (columnPtr++)];
            currInputOldId = dUtils::AigNodeID(currInputLit);
            
            

            
            
            
            
            
            
            
            
            
            
            

            
            
            
            
            
            
            
            
            
            
            
            
            

            if (dUtils::AigIsPIConst(currInputOldId, nPIs)) {
                
                vLocalReconstructArrays[localArrayStartIdx + i] = currInputLit;
                
                vLocalReconstructLevels[localArrayStartIdx + i] = 0;
            } else {
                currInputNewLit = vCoverNodeNewLitMapping[vNodeCoverIdMapping[currInputOldId]];
                
                vLocalReconstructArrays[localArrayStartIdx + i] = dUtils::AigNodeNotCond(
                    currInputNewLit, dUtils::AigNodeIsComplement(currInputLit)
                );
                currInputNewId = dUtils::AigNodeID(currInputNewLit);
                
                

                
                if (dUtils::AigIsPIConst(currInputNewId, nPIs))
                    vLocalReconstructLevels[localArrayStartIdx + i] = 0;
                else {
                    
                    int retrieveRes;
                    retrieveRes = retrieve_single<uint32, uint32>(
                        htLevelKeys, htLevelValues, (uint32)currInputNewId, htLevelCapacity
                    );
                    assert(retrieveRes != (HASHTABLE_EMPTY_VALUE<uint32, uint32>));
                    vLocalReconstructLevels[localArrayStartIdx + i] = retrieveRes;
                }
                
            }
        }
        
        

        
        
        
        
        
        
        

        if (sortDecId) {
            serial::sort(
                serial::seq, 
                serial::make_zip_iterator(serial::make_tuple(&vLocalReconstructArrays[localArrayStartIdx], 
                                          &vLocalReconstructLevels[localArrayStartIdx])), 
                serial::make_zip_iterator(serial::make_tuple(&vLocalReconstructArrays[localArrayStartIdx + length], 
                                          &vLocalReconstructLevels[localArrayStartIdx + length])), 
                dUtils::decreaseLevelIds<int, int>()
            );

            
            
            
            
            
            
            
            
            
            
        } else {
            serial::shuffle(serial::seq, 
                        serial::make_zip_iterator(serial::make_tuple(&vLocalReconstructArrays[localArrayStartIdx], 
                                          &vLocalReconstructLevels[localArrayStartIdx])), 
                        serial::make_zip_iterator(serial::make_tuple(&vLocalReconstructArrays[localArrayStartIdx + length], 
                                          &vLocalReconstructLevels[localArrayStartIdx + length])), 
                        rng);

            serial::sort(
                serial::seq, 
                serial::make_zip_iterator(serial::make_tuple(&vLocalReconstructArrays[localArrayStartIdx], 
                                          &vLocalReconstructLevels[localArrayStartIdx])), 
                serial::make_zip_iterator(serial::make_tuple(&vLocalReconstructArrays[localArrayStartIdx + length], 
                                          &vLocalReconstructLevels[localArrayStartIdx + length])), 
                dUtils::decreaseLevels<int, int>()
            );
        }
        

        
    }
}


 void addBackLocalArrays(int * vLocalReconstructArrays, int * vLocalReconstructLevels, int * vLocalReconstructLens, 
                                   const uint32 * vStepNodeValues, const int * vStepNodeMask, const uint32 * vStepNodeLevels,
                                   const int nReadyCovers, const int maxCoverLen) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    
    if (idx < nReadyCovers && vStepNodeMask[idx] != 0) {
        int litToInsert = (vStepNodeMask[idx] == 2 ? vStepNodeValues[idx] : (vStepNodeValues[idx] << 1));
        int localArrayStartIdx = idx * maxCoverLen;
        int length = vLocalReconstructLens[idx];
        int i;
        int temp;

        
        for (i = 0; i < length; i++) {
            if (vLocalReconstructArrays[localArrayStartIdx + i] == litToInsert)
                return;
        }

        
        vLocalReconstructArrays[localArrayStartIdx + length] = litToInsert;
        vLocalReconstructLevels[localArrayStartIdx + length] = vStepNodeLevels[idx];
        vLocalReconstructLens[idx]++;

        
        for (i = length; i > 0; i--) {
            if (vLocalReconstructLevels[localArrayStartIdx + i] <= 
                vLocalReconstructLevels[localArrayStartIdx + i - 1])
                break;

            temp = vLocalReconstructArrays[localArrayStartIdx + i];
            vLocalReconstructArrays[localArrayStartIdx + i] = vLocalReconstructArrays[localArrayStartIdx + i - 1];
            vLocalReconstructArrays[localArrayStartIdx + i - 1] = temp;

            temp = vLocalReconstructLevels[localArrayStartIdx + i];
            vLocalReconstructLevels[localArrayStartIdx + i] = vLocalReconstructLevels[localArrayStartIdx + i - 1];
            vLocalReconstructLevels[localArrayStartIdx + i - 1] = temp;
        }
    }
}

 void recordReconstructedCovers(const int * vLocalReconstructArrays, const int * vLocalReconstructLens, 
                                          const int * vGatheredReadyCovers, const int * vNodeCoverIdMapping, int * vCoverNodeNewLitMapping, 
                                          const int nReadyCovers, const int maxCoverLen) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nReadyCovers) {
        int newLit;
        if (vLocalReconstructLens[idx] == 0) {
            
            newLit = dUtils::AigConst0;
            
            
        } else {
            assert(vLocalReconstructLens[idx] == 1);
            newLit = vLocalReconstructArrays[idx * maxCoverLen];
            
            
        }
        
        int nodeId = vGatheredReadyCovers[idx];
        int coverId = vNodeCoverIdMapping[nodeId];
        vCoverNodeNewLitMapping[coverId] = newLit;
    }
}

 void genReadyMask(const int * vCoverNodeIdMapping, const int * vNodeCoverIdMapping, 
                             const int * vCoverTable, const int * vCoverTableLinks, const int * vCoverTableLens, 
                             const int * vCoverNodeNewLitMapping, int * vThisIterReady, const int arrayLen, const int nPIs) {
    
    
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx > 0 && idx < arrayLen) {
        
        if (vCoverNodeNewLitMapping[idx] >= 0) {
            
            vThisIterReady[idx] = 0;
        } else {
            
            int nodeId = vCoverNodeIdMapping[idx];
            int ready = 1;
            int currRowIdx = nodeId;
            int columnPtr = 0;
            int length = vCoverTableLens[nodeId];
            int currInputId;

            for (int i = 0; i < length; i++) {
                
                if (columnPtr == COVER_TABLE_NUM_COLS) {
                    columnPtr = 0;
                    currRowIdx = vCoverTableLinks[currRowIdx];
                }
                currInputId = dUtils::AigNodeID(
                    vCoverTable[currRowIdx * COVER_TABLE_NUM_COLS + (columnPtr++)]
                );

                if (dUtils::AigIsPIConst(currInputId, nPIs))
                    continue;

                if (vCoverNodeNewLitMapping[vNodeCoverIdMapping[currInputId]] == -1) {
                    
                    ready = 0;
                    break;
                }
            }

            vThisIterReady[idx] = ready;
        }
    }
}

 void gatherByScannedMask(int * vScannedMask, int * vGathered, const int arrayLen, const int idOffset=0) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < arrayLen) {
        if (idx == 0) {
            
            if (vScannedMask[0] == 1)
                vGathered[0] = idOffset;
        } else {
            
            if (vScannedMask[idx] > vScannedMask[idx - 1])
                vGathered[vScannedMask[idx] - 1] = idx + idOffset;
        }
    }
}

int gatherByMask(int * vMask, int * vGathered, const int arrayLen, const int idOffset) {
    
    
    int nGathered = -1;

    serial::inclusive_scan(serial::device, vMask, vMask + arrayLen, vMask);
    hostSynchronize();
    hostCopy(&nGathered, &vMask[arrayLen - 1], sizeof(int), 0);
    assert(nGathered != -1);

    if (nGathered > 0) {
        launch(NUM_BLOCKS(arrayLen, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { gatherByScannedMask(
            vMask, vGathered, arrayLen, idOffset
        ); });
    }
    return nGathered;
}

int getReadyCovers(const int * vCoverNodeIdMapping, const int * vNodeCoverIdMapping, 
                   const int * vCoverTable, const int * vCoverTableLinks, const int * vCoverTableLens, 
                   const int * vCoverNodeNewLitMapping, int * vThisIterReady, int * vGatheredReadyCovers, 
                   const int nCovers, const int nPIs) {
    
    int nReadyCovers = -1;

    launch(NUM_BLOCKS(nCovers + 1, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { genReadyMask(
        vCoverNodeIdMapping, vNodeCoverIdMapping, vCoverTable, vCoverTableLinks, vCoverTableLens, 
        vCoverNodeNewLitMapping, vThisIterReady, nCovers + 1, nPIs
    ); });

    nReadyCovers = gatherByMask(vThisIterReady + 1, vGatheredReadyCovers, nCovers, 1);

    return nReadyCovers;
}


 void markIsCoverOutput(const int * vCoverTableLens, int * vMarks, const int arrayLen) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < arrayLen) {
        vMarks[idx] = (vCoverTableLens[idx] != -1 ? 1 : 0);
    }
}

 void getCoverToNodeIdMapping(const int * vNodeCoverIdMapping, const int * vCoverTableLens, 
                                        int * vCoverNodeIdMapping, const int arrayLen) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < arrayLen) {
        if (vCoverTableLens[idx] != -1) {
            
            vCoverNodeIdMapping[vNodeCoverIdMapping[idx]] = idx;
        }
    }
}

 void gatherWithFilter(int * isEnd, 
                                 const int * vCoverTable, const int * vCoverTableLinks, 
                                 const int * vNodes, const int * vCoverRanges, int * vCanonTable, 
                                 int * vNewGlobalList, int * vNodesFilter, const int nPIs, const int arrayLen) {
    
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < arrayLen) {
        int dstStartIdx = (idx == 0 ? 0 : vCoverRanges[idx - 1]);
        
        int dstEndIdx = vCoverRanges[idx];

        int fatherLit = vNodes[idx];
        int fatherId = dUtils::AigNodeID(fatherLit);
        
        
        
        

        int currRowIdx, columnPtr;
        currRowIdx = fatherId;
        columnPtr = 0;

        int laterThread, currLit, currId;
        for (int i = dstStartIdx; i < dstEndIdx; i++) {
            
            if (columnPtr == COVER_TABLE_NUM_COLS) {
                columnPtr = 0;
                currRowIdx = vCoverTableLinks[currRowIdx];
            }
            currLit = vCoverTable[currRowIdx * COVER_TABLE_NUM_COLS + columnPtr];
            columnPtr++;
            currId = dUtils::AigNodeID(currLit);
            vNewGlobalList[i] = currLit;

            
            if (!dUtils::AigIsNode(currId, nPIs)) {
                
                vNodesFilter[i] = 0;
                continue;
            }

            
            laterThread = sequentialCAS(&vCanonTable[currId], 0, 1);
            
            if (!laterThread) {
                
                
                vNodesFilter[i] = 1;
                
            } else {
                
                vNodesFilter[i] = -1;
            }
        }
    }
}

 int localCoverTravToTable(int nodeLit, const int * pFanin0, const int * pFanin1, const int * pNumFanouts, 
                                     int * vCoverTable, int * vCoverTableLinks, int * vCoverTableLens, int * nCoverTableNext,
                                     int * superLen, const int nPIs) {
    
    
    
    int nodeId, outputNodeId;
    int i, currLit, checkLit, samePolarFlag;
    int currRowIdx, lastRowIdx, columnPtr;
    int checkCurrRowIdx, checkColumnPtr; 

    int stack[DFS_COVER_STACK_SIZE];
    int stackTop = -1;
    stack[++stackTop] = nodeLit;

    
    outputNodeId = dUtils::AigNodeID(nodeLit);
    vCoverTableLinks[outputNodeId] = 0;
    
    currRowIdx = outputNodeId;
    columnPtr = 0;

    while (stackTop != -1) {
        
        currLit = stack[stackTop--];

        
        samePolarFlag = 0;
        checkCurrRowIdx = outputNodeId;
        for (i = 0, checkColumnPtr = 0; i < *superLen; i++, checkColumnPtr++) {
            
            if (checkColumnPtr == COVER_TABLE_NUM_COLS) {
                checkColumnPtr = 0;
                assert(vCoverTableLinks[checkCurrRowIdx] > checkCurrRowIdx);
                checkCurrRowIdx = vCoverTableLinks[checkCurrRowIdx];
            }
            checkLit = vCoverTable[checkCurrRowIdx * COVER_TABLE_NUM_COLS + checkColumnPtr];

            if (checkLit == currLit) {
                
                samePolarFlag = 1;
                break;
            } else if (checkLit == dUtils::AigNodeNot(currLit)) {
                
                vCoverTableLens[outputNodeId] = 0;
                return 0;
            }
        }

        
        if (samePolarFlag)
            continue;
        
        
        nodeId = dUtils::AigNodeID(currLit);
        
        if (currLit != nodeLit && 
            (dUtils::AigNodeIsComplement(currLit) || !dUtils::AigIsNode(nodeId, nPIs) || pNumFanouts[nodeId] > 1 
                || stackTop+2>=DFS_COVER_STACK_SIZE || *superLen+2*(stackTop+1)+1 >= MAX_LOCAL_COVER_SIZE )
            ) {
            
            if (columnPtr == COVER_TABLE_NUM_COLS) {
                
                lastRowIdx = currRowIdx;
                currRowIdx = sequentialAdd(nCoverTableNext, 1);
                vCoverTableLinks[lastRowIdx] = currRowIdx;
                vCoverTableLinks[currRowIdx] = 0;
                columnPtr = 0;
            }
            vCoverTable[currRowIdx * COVER_TABLE_NUM_COLS + columnPtr] = currLit;
            columnPtr++;

            (*superLen)++;
            continue;
        }

        
        stack[++stackTop] = pFanin1[nodeId];
        stack[++stackTop] = pFanin0[nodeId];

        assert(stackTop < DFS_COVER_STACK_SIZE);
    }

    vCoverTableLens[outputNodeId] = *superLen;
    return 1;
}

 void coverFindingToTable(int * vNodes, int * vNodesStatus, int * vLastAppearLevel, 
                                    const int * pFanin0, const int * pFanin1, const int * pNumFanouts, 
                                    int * vCoverTable, int * vCoverTableLinks, int * vCoverTableLens, int * nCoverTableNext,
                                    const int nPIs, const int arrayLen, const int levelCount) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < arrayLen) {
        
        
        
        
        

        
        
        int nodeId = vNodes[idx];
        int thisLit = (nodeId << 1); 
        int superLen = 0;
        int ret;

        
        vLastAppearLevel[nodeId] = levelCount;

        if (vCoverTableLinks[nodeId] != -1) {
            
            
            
            superLen = vCoverTableLens[nodeId];
            
            ret = (superLen != 0);
        } else {
            
            ret = localCoverTravToTable(
                thisLit, pFanin0, pFanin1, pNumFanouts, 
                vCoverTable, vCoverTableLinks, vCoverTableLens, nCoverTableNext,
                &superLen, nPIs
            );
        }

        if (!ret) {
            
            

            
            
            
            
            
            
            
            vNodes[idx] = 0;
        } else {
            assert(superLen > 1);
            assert(superLen <= MAX_LOCAL_COVER_SIZE);
            
            
            
            int currRowIdx, columnPtr;
            currRowIdx = nodeId;
            columnPtr = 0;

            int currLit, currId;
            for (int i = 0; i < superLen; i++) {
                
                if (columnPtr == COVER_TABLE_NUM_COLS) {
                    columnPtr = 0;
                    currRowIdx = vCoverTableLinks[currRowIdx];
                }
                currLit = vCoverTable[currRowIdx * COVER_TABLE_NUM_COLS + columnPtr];
                columnPtr++;
                currId = dUtils::AigNodeID(currLit);
                if (dUtils::AigIsNode(currId, nPIs))
                    vNodesStatus[currId] = 1;
                
                
                
            }
            
            
        }

    }
}

 void findLevelNodeRanges(const int * vLastAppearLevel, int * vLastAppearLevelRanges, const int nCovers) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx == nCovers - 1) {
        printf("*** Max Level: %d\n", vLastAppearLevel[idx]);
        vLastAppearLevelRanges[vLastAppearLevel[idx]] = idx + 1;
    } else if (idx < nCovers - 1) {
        if (vLastAppearLevel[idx] < vLastAppearLevel[idx + 1]) {
            vLastAppearLevelRanges[vLastAppearLevel[idx]] = idx + 1;
        }
    }
}

 void parseOutputRes(const uint64 * vReconstructedKeys, 
                               const uint32 * htOutKeys, const uint32 * htOutValues, const int htOutCapacity,
                               int * vFanin0New, int * vFanin1New, int * vNumFanoutsNew, 
                               const int nEntries, const int nPIs) {
    
    
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nEntries) {
        uint64 key = vReconstructedKeys[idx];
        uint32 oldLit0, oldLit1, oldId0, oldId1, newId0, newId1;
        unbindAndNodeKeys(key, &oldLit0, &oldLit1);

        oldId0 = dUtils::AigNodeID(oldLit0);
        oldId1 = dUtils::AigNodeID(oldLit1);

        if (dUtils::AigIsPIConst(oldId0, nPIs))
            newId0 = oldId0;
        else
            newId0 = retrieve_single<uint32, uint32>(htOutKeys, htOutValues, oldId0, htOutCapacity);
        
        if (dUtils::AigIsPIConst(oldId1, nPIs))
            newId1 = oldId1;
        else
            newId1 = retrieve_single<uint32, uint32>(htOutKeys, htOutValues, oldId1, htOutCapacity);
        assert(newId0 != (HASHTABLE_EMPTY_VALUE<uint32, uint32>));
        assert(newId1 != (HASHTABLE_EMPTY_VALUE<uint32, uint32>));

        vFanin0New[idx] = dUtils::AigNodeLitCond(newId0, dUtils::AigNodeIsComplement(oldLit0));
        vFanin1New[idx] = dUtils::AigNodeLitCond(newId1, dUtils::AigNodeIsComplement(oldLit1));
        sequentialAdd(&vNumFanoutsNew[newId0], 1);
        sequentialAdd(&vNumFanoutsNew[newId1], 1);
    }
}

 void processPO(const int * d_pOuts, const int * vNodeCoverIdMapping, const int * vCoverNodeNewLitMapping, 
                          const uint32 * htOutKeys, const uint32 * htOutValues, const int htOutCapacity,
                          int * vNewOuts, int * vNumFanoutsNew, const int nPOs, const int nPIs) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nPOs) {
        int oldLit = d_pOuts[idx];
        int oldId = dUtils::AigNodeID(oldLit);

        
        if (dUtils::AigIsPIConst(oldId, nPIs)) {
            vNewOuts[idx] = oldLit;
            sequentialAdd(&vNumFanoutsNew[oldId], 1);
        } else {
            int newLit = vCoverNodeNewLitMapping[vNodeCoverIdMapping[oldId]];
            assert(newLit != -1);
            int outId = retrieve_single<uint32, uint32>(htOutKeys, htOutValues, dUtils::AigNodeID(newLit), htOutCapacity);
            if (outId == (HASHTABLE_EMPTY_VALUE<uint32, uint32>)) {
                
                printf("oldId: %d, coverId: %d, newLit: %d\n", oldId, vNodeCoverIdMapping[oldId], newLit);
                outId = dUtils::AigNodeID(newLit);
                assert(dUtils::AigIsPIConst(outId, nPIs));
            }
            assert(outId != (HASHTABLE_EMPTY_VALUE<uint32, uint32>));

            vNewOuts[idx] = dUtils::AigNodeLitCond(outId, dUtils::AigNodeIsComplement(oldLit)^dUtils::AigNodeIsComplement(newLit));
            sequentialAdd(&vNumFanoutsNew[outId], 1);
        }
    }
}

std::tuple<int *, int *, int *, int *, int> 
    balancePerformV2(int nObjs, int nPIs, int nPOs, int nNodes, 
                     int * d_pFanin0, int * d_pFanin1, int * d_pOuts, 
                     int * d_pNumFanouts, int sortDecId) {
    int levelCount = 0;
    int * vNodes, * vNodes2; 
    int * vNodesStatus;
    int * vNodesIndices;
    int * vNodesFilter;      
    int * vCoverWiseLens;    
    int * vCoverRanges;      
    
    int * vCanonTable;       
    int * vLastAppearLevel;  
    int * vLastAppearLevelNodes;  
    int * vLastAppearLevelRanges; 

    
    int * vCoverTable;
    int * vCoverTableLinks;  
    int * vCoverTableLens;
    int * nCoverTableNext;

    

    
    
    auto start_t = clock();
    
    int globalListLen = nPOs > 131072 ? nPOs : 131072; 
    int globalListLen2 = globalListLen;                

    hostAlloc(&vNodes, (size_t)(nObjs > nPOs ? nObjs : nPOs) * sizeof(int));
    hostAlloc(&vNodes2, globalListLen2 * sizeof(int));
    hostAlloc(&vNodesFilter, globalListLen2 * sizeof(int));
    hostAlloc(&vCoverWiseLens, globalListLen * sizeof(int));
    hostAlloc(&vCoverRanges, globalListLen * sizeof(int));
    hostCopy(vNodes, d_pOuts, nPOs * sizeof(int), 0);
    hostAlloc(&vNodesStatus, nObjs * sizeof(int));
    hostAlloc(&vNodesIndices, nObjs * sizeof(int));

    hostAlloc(&vCanonTable, nObjs * sizeof(int));
    hostAlloc(&vLastAppearLevel, nObjs * sizeof(int));
    hostAlloc(&vLastAppearLevelNodes, nObjs * sizeof(int));
    hostSet(vCanonTable, 0, nObjs * sizeof(int));
    hostSet(vLastAppearLevel, -1, nObjs * sizeof(int));

    hostAlloc(&vCoverTable, 2 * nObjs * COVER_TABLE_NUM_COLS * sizeof(int));
    hostAlloc(&vCoverTableLinks, 2 * nObjs * sizeof(int));
    hostAlloc(&vCoverTableLens, nObjs * sizeof(int));
    hostAlloc(&nCoverTableNext, sizeof(int));
    hostSet(vCoverTableLinks, -1, 2 * nObjs * sizeof(int));
    hostSet(vCoverTableLens, -1, nObjs * sizeof(int));
    hostCopy(nCoverTableNext, &nObjs, sizeof(int), 0);

    isEnd = 1;
    hostSynchronize();

    
    int currLen = nPOs, newLen;
    
    launch(NUM_BLOCKS(nPOs, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { checkCoverTravEnd(
        &isEnd, vNodes, vNodesFilter, vCanonTable, nPIs, nPOs
    ); });
    hostSynchronize();
    if (!isEnd) {
        
        int * pFilteredEnd = serial::remove_if(
            serial::device, vNodes, vNodes + nPOs, vNodesFilter, dUtils::isNotOne<int>()
        );
        currLen = pFilteredEnd - vNodes;
    }
    if (isEnd || currLen == 0)
        return {NULL, NULL, NULL, NULL, 0};

    #ifdef DEBUG
        launch(1, 1, [&] { printLevelInfo(vNodes, vNodesFilter, 0, nPOs, nPIs, nPOs); });
        hostSynchronize();
    #endif

    
    serial::sequence(serial::device, vNodesIndices, vNodesIndices + nObjs);

    do {
        hostSet(vNodesStatus, 0, nObjs * sizeof(int));

        
        launch(NUM_BLOCKS(currLen, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { coverFindingToTable(
            vNodes, vNodesStatus, vLastAppearLevel, d_pFanin0, d_pFanin1, d_pNumFanouts,
            vCoverTable, vCoverTableLinks, vCoverTableLens, nCoverTableNext, 
            nPIs, currLen, levelCount
        ); });
        hostSynchronize();

        
        int * pNewGlobalListEnd = serial::copy_if(
            serial::device, vNodesIndices, vNodesIndices + nObjs,
            vNodesStatus, vNodes, dUtils::isOne<int>()
        );
        newLen = pNewGlobalListEnd - vNodes;

        
        currLen = newLen;

        levelCount++;
        #ifdef DEBUG
            printf("Level %d, global list len %d\n", levelCount, currLen);
            launch(1, 1, [&] { printLevelInfo(vNodes, vNodesFilter, levelCount, currLen, nPIs, nPOs); });
            printLevelFilterStats(vNodesFilter, levelCount, currLen);
            hostSynchronize();
        #endif

    } while (currLen > 0);

    hostSynchronize();
    auto phase1_t = clock();

    printf("Phase 1 time: %lf\n", (phase1_t - start_t) / (double) CLOCKS_PER_SEC);

    
    int * pMaxCoverLen = serial::max_element(serial::device, vCoverTableLens, vCoverTableLens + nObjs);
    int maxCoverLen;
    hostSynchronize();
    hostCopy(&maxCoverLen, pMaxCoverLen, sizeof(int), 0);
    if (1) {
        printf("Max cover len: %d\n", maxCoverLen);
    }
    

    

    
    int nCovers;
    int * vNodeCoverIdMapping; 
    int * vCoverNodeIdMapping; 
    int * vCoverNodeNewLitMapping; 
    int * vThisIterReady; 
    int * vGatheredReadyCovers; 

    int * vLocalReconstructArrays; 
    int * vLocalReconstructLevels; 
    int * vLocalReconstructLens;   

    uint64 * vStepNodeKeys;        
    uint32 * vStepNodeValues;
    int * vStepNodeMask;
    uint32 * vStepNodeLevels;

    auto phase2_start_t = clock();

    hostAlloc(&vNodeCoverIdMapping, nObjs * sizeof(int));

    
    HashTable<uint32, uint32> levelHashTable((int)(nObjs / HT_LOAD_FACTOR));
    HashTable<uint64, uint32> reconstructHashTable((int)(nObjs / HT_LOAD_FACTOR));
    
    uint32 * htLevelKeys = levelHashTable.get_keys_storage();
    uint32 * htLevelValues = levelHashTable.get_values_storage();
    int htLevelCapacity = levelHashTable.get_capacity();
    uint64 * htReconstructKeys = reconstructHashTable.get_keys_storage();
    uint32 * htReconstructValues = reconstructHashTable.get_values_storage();
    int htReconstructCapacity = reconstructHashTable.get_capacity();

    
    launch(NUM_BLOCKS(nObjs, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { markIsCoverOutput(
        vCoverTableLens, vNodeCoverIdMapping, nObjs
    ); });
    
    
    serial::inclusive_scan(serial::device, vNodeCoverIdMapping, vNodeCoverIdMapping + nObjs, vNodeCoverIdMapping);
    hostSynchronize();

    
    hostCopy(&nCovers, &vNodeCoverIdMapping[nObjs - 1], sizeof(int), 0);
    hostSynchronize();

    printf("Total number of covers: %d\n", nCovers);
    
    
    hostAlloc(&vLastAppearLevelRanges, levelCount * sizeof(int));
    
    serial::sequence(serial::device, vLastAppearLevelNodes, vLastAppearLevelNodes + nObjs);
    int * pNewLastAppearLevelNodesEnd = serial::remove_if(
        serial::device, vLastAppearLevelNodes, vLastAppearLevelNodes + nObjs, vLastAppearLevel, dUtils::isMinusOne<int>()
    );
    int * pNewLastAppearLevelEnd = serial::remove(serial::device, vLastAppearLevel, vLastAppearLevel + nObjs, -1);
    assert(pNewLastAppearLevelNodesEnd - vLastAppearLevelNodes == nCovers);
    assert(pNewLastAppearLevelEnd - vLastAppearLevel == nCovers);

    
    serial::sort_by_key(
        serial::device, vLastAppearLevel, vLastAppearLevel + nCovers, vLastAppearLevelNodes
    );
    
    launch(NUM_BLOCKS(nCovers, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { findLevelNodeRanges(vLastAppearLevel, vLastAppearLevelRanges, nCovers); });
    hostSynchronize();

    
    const int iterLen = 32768;

    int * levelRanges = (int *) malloc(levelCount * sizeof(int));
    hostCopy(levelRanges, vLastAppearLevelRanges, levelCount * sizeof(int), 0);

    int maxReadyCovers = levelRanges[0];
    for(int i=1; i<levelCount; i++)
        maxReadyCovers = max(maxReadyCovers, levelRanges[i] - levelRanges[i-1]);
    maxReadyCovers = min(maxReadyCovers, iterLen);

    hostAlloc(&vCoverNodeIdMapping, (nCovers + 1) * sizeof(int));
    hostAlloc(&vCoverNodeNewLitMapping, (nCovers + 1) * sizeof(int));
    hostAlloc(&vThisIterReady, (nCovers + 1) * sizeof(int));
    hostAlloc(&vGatheredReadyCovers, nCovers * sizeof(int));
    gpuErrchk( hostAlloc(&vLocalReconstructArrays, (size_t)maxReadyCovers * (size_t)maxCoverLen * sizeof(int)) );
    gpuErrchk( hostAlloc(&vLocalReconstructLevels, (size_t)maxReadyCovers * (size_t)maxCoverLen * sizeof(int)) );
    hostAlloc(&vLocalReconstructLens, nCovers * sizeof(int));
    hostAlloc(&vStepNodeKeys, nCovers * sizeof(uint64));
    hostAlloc(&vStepNodeValues, nCovers * sizeof(uint32));
    hostAlloc(&vStepNodeMask, nCovers * sizeof(int));
    hostAlloc(&vStepNodeLevels, nCovers * sizeof(uint32));
    
    hostSet(vCoverNodeNewLitMapping, -1, (nCovers + 1) * sizeof(int));
    hostSynchronize();

    
    launch(NUM_BLOCKS(nObjs, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { getCoverToNodeIdMapping(
        vNodeCoverIdMapping, vCoverTableLens, vCoverNodeIdMapping, nObjs
    ); });
    hostSynchronize();

    

    uint64 * vReconstructedKeys;
    uint32 * vReconstructedIds, * vOutIds;
    int * vNewOuts;
    hostAlloc(&vReconstructedKeys, nObjs * sizeof(uint64));
    hostAlloc(&vReconstructedIds, nObjs * sizeof(uint32));
    hostAlloc(&vOutIds, nObjs * sizeof(uint32));
    hostAlloc(&vNewOuts, nPOs * sizeof(int));

    int nReadyCovers, nReconstructed = 0;
    int newIdCounter = nPIs + 1;

    
    
    
    
    levelCount--;

    while (levelCount >= 0) {
        int readyStartIdx = (levelCount == 0 ? 0 : levelRanges[levelCount - 1]);
        nReadyCovers = levelRanges[levelCount] - readyStartIdx;

        #ifdef DEBUG
            printf("Number of ready covers: %d\n", nReadyCovers);
        #endif
        nReconstructed += nReadyCovers;

        int innerExpandTimes = (nReadyCovers + iterLen - 1) / iterLen;
        for (int i = 0; i < innerExpandTimes; i++) {
            int thisReadyStartIdx = readyStartIdx + i * iterLen;
            int thisReadyCovers = (i == innerExpandTimes - 1 ? (nReadyCovers - (innerExpandTimes - 1) * iterLen) : iterLen);
            assert(thisReadyCovers > 0);

            
            launch(NUM_BLOCKS(thisReadyCovers, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { prepareReconstructArrays(
                vLastAppearLevelNodes + thisReadyStartIdx, vNodeCoverIdMapping, vCoverNodeIdMapping, vCoverNodeNewLitMapping, 
                vCoverTable, vCoverTableLinks, vCoverTableLens, 
                htLevelKeys, htLevelValues, htLevelCapacity, 
                vLocalReconstructArrays, vLocalReconstructLevels, vLocalReconstructLens,
                thisReadyCovers, nPIs, maxCoverLen, sortDecId
            ); });
            

            #ifdef DEBUG
                launch(1, 1, [&] { printLocalReconstructArray(
                    vLocalReconstructArrays, vLocalReconstructLens, vLocalReconstructLevels, 
                    thisReadyCovers, maxCoverLen, nPIs, nPOs
                ); });
                hostSynchronize();
            #endif

            
            while (true) {
                
                assert(INT_MAX - newIdCounter > thisReadyCovers);
                getTopTwoNodes(
                    vLocalReconstructArrays, vLocalReconstructLevels, vLocalReconstructLens, 
                    htReconstructKeys, htReconstructValues, htReconstructCapacity, 
                    htLevelKeys, htLevelValues, htLevelCapacity,
                    vStepNodeKeys, vStepNodeValues, vStepNodeMask, vStepNodeLevels, 
                    newIdCounter, thisReadyCovers, nPIs, nPOs, maxCoverLen
                );
                
                int maxMask = serial::reduce(serial::device, vStepNodeMask, vStepNodeMask + thisReadyCovers, 0, serial::maximum<int>());
                hostSynchronize();
                assert(maxMask >= 0 && maxMask <= 2);
                if (maxMask == 0)
                    break;
                
                
                
                
                
                reconstructHashTable.insert_batch_no_update_masked(vStepNodeKeys, vStepNodeValues, vStepNodeMask, thisReadyCovers);
                
                reconstructHashTable.retrieve_batch_masked(vStepNodeKeys, vStepNodeValues, vStepNodeMask, thisReadyCovers);

                
                int maxId = serial::transform_reduce(
                    serial::device,
                    serial::make_zip_iterator(serial::make_tuple(vStepNodeValues, vStepNodeMask)),
                    serial::make_zip_iterator(serial::make_tuple(vStepNodeValues + thisReadyCovers, vStepNodeMask + thisReadyCovers)),
                    dUtils::getValueFilteredByMask<uint32, int>(1), 
                    0,                                              
                    serial::maximum<uint32>()
                );
                
                if (maxId != 0) {
                    
                    newIdCounter = maxId + 1;
                }

                
                
                levelHashTable.insert_batch_no_update_masked(vStepNodeValues, vStepNodeLevels, vStepNodeMask, thisReadyCovers);

                
                launch(NUM_BLOCKS(thisReadyCovers, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { addBackLocalArrays(
                    vLocalReconstructArrays, vLocalReconstructLevels, vLocalReconstructLens, 
                    vStepNodeValues, vStepNodeMask, vStepNodeLevels, thisReadyCovers, maxCoverLen
                ); });
                hostSynchronize();

            }

            
            launch(NUM_BLOCKS(thisReadyCovers, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { recordReconstructedCovers(
                vLocalReconstructArrays, vLocalReconstructLens, 
                vLastAppearLevelNodes + thisReadyStartIdx, vNodeCoverIdMapping, vCoverNodeNewLitMapping, 
                thisReadyCovers, maxCoverLen
            ); });
            
            hostSynchronize();
        }

        
        

        
        
        
        
        
        levelCount--;
    }
    printf("Reconstruct complete! #reconstructed covers = %d\n", nReconstructed);
    assert(nReconstructed == nCovers);

    

    
    int nEntries = reconstructHashTable.retrieve_all(vReconstructedKeys, vReconstructedIds, nObjs, 1);

    

    
    HashTable<uint32, uint32> newToOutId((int)(nEntries / HT_LOAD_FACTOR));
    uint32 * htOutKeys = newToOutId.get_keys_storage();
    uint32 * htOutValues = newToOutId.get_values_storage();
    int htOutCapacity = newToOutId.get_capacity();

    serial::sequence(serial::device, vOutIds, vOutIds + nEntries, nPIs + 1, 1);
    newToOutId.insert_batch_no_update(vReconstructedIds, vOutIds, nEntries);

    int nObjsNew = nEntries + nPIs + 1;
    int * vFanin0New, * vFanin1New, * vNumFanoutsNew;
    gpuErrchk( hostAlloc(&vFanin0New, sizeof(int) * nObjsNew) );
    gpuErrchk( hostAlloc(&vFanin1New, sizeof(int) * nObjsNew) );
    gpuErrchk( hostAlloc(&vNumFanoutsNew, sizeof(int) * nObjsNew) );
    hostSet(vNumFanoutsNew, 0, nObjsNew * sizeof(int));

    
    hostCopy(vFanin0New, d_pFanin0, (nPIs + 1) * sizeof(int), 0);
    hostCopy(vFanin1New, d_pFanin1, (nPIs + 1) * sizeof(int), 0);
    hostSynchronize();

    
    launch(NUM_BLOCKS(nEntries, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { parseOutputRes(
        vReconstructedKeys, htOutKeys, htOutValues, htOutCapacity, 
        vFanin0New + nPIs + 1, vFanin1New + nPIs + 1, vNumFanoutsNew, nEntries, nPIs
    ); });

    
    hostSynchronize();

    
    launch(NUM_BLOCKS(nPOs, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { processPO(
        d_pOuts, vNodeCoverIdMapping, vCoverNodeNewLitMapping, 
        htOutKeys, htOutValues, htOutCapacity, 
        vNewOuts, vNumFanoutsNew, nPOs, nPIs
    ); });
    hostSynchronize();

    printf("#nodes = %d\n", nEntries);

#ifdef DEBUG
    int * resultFanin0, * resultFanin1, * resultNumFanouts, * resultPOs;
    resultFanin0 = (int *) malloc(nObjsNew * sizeof(int));
    resultFanin1 = (int *) malloc(nObjsNew * sizeof(int));
    resultNumFanouts = (int *) malloc(nObjsNew * sizeof(int));
    resultPOs = (int *) malloc(nPOs * sizeof(int));

    hostCopy(resultFanin0, vFanin0New, nObjsNew * sizeof(int), 0);
    hostCopy(resultFanin1, vFanin1New, nObjsNew * sizeof(int), 0);
    hostCopy(resultNumFanouts, vNumFanoutsNew, nObjsNew * sizeof(int), 0);
    hostCopy(resultPOs, vNewOuts, nPOs * sizeof(int), 0);

    printResults(resultFanin0, resultFanin1, resultNumFanouts, resultPOs, nEntries, nPIs, nPOs);
    free(resultFanin0);
    free(resultFanin1);
    free(resultNumFanouts);
    free(resultPOs);
#endif

    
    hostFree(vNodes);
    hostFree(vNodes2);
    hostFree(vNodesFilter);
    hostFree(vCoverWiseLens);
    hostFree(vCoverRanges);
    hostFree(vNodesStatus);
    hostFree(vNodesIndices);

    hostFree(vCanonTable);
    hostFree(vCoverTable);
    hostFree(vCoverTableLinks);
    hostFree(vCoverTableLens);
    hostFree(nCoverTableNext);
    hostFree(vLastAppearLevel);
    hostFree(vLastAppearLevelNodes);
    hostFree(vLastAppearLevelRanges);
    free(levelRanges);

    hostFree(vNodeCoverIdMapping);
    hostFree(vCoverNodeIdMapping);
    hostFree(vCoverNodeNewLitMapping);
    hostFree(vThisIterReady);
    hostFree(vGatheredReadyCovers);
    hostFree(vLocalReconstructArrays);
    hostFree(vLocalReconstructLevels);
    hostFree(vLocalReconstructLens);
    hostFree(vStepNodeKeys);
    hostFree(vStepNodeValues);
    hostFree(vStepNodeMask);
    hostFree(vStepNodeLevels);

    hostFree(vReconstructedKeys);
    hostFree(vReconstructedIds);
    hostFree(vOutIds);

    auto phase2_t = clock();
    printf("Phase 2 time: %lf\n", (phase2_t - phase2_start_t) / (double) CLOCKS_PER_SEC);
    printf("Total time: %lf\n", (phase2_t - start_t) / (double) CLOCKS_PER_SEC);

    return {vFanin0New, vFanin1New, vNumFanoutsNew, vNewOuts, nEntries};
}

void printResults(const int * resultFanin0, const int * resultFanin1, const int * resultNumFanouts, const int * resultPOs,
                  const int len, const int nPIs, const int nPOs) {
    printf("-------Balanced AIG-------\n");
    printf("id\tfanin0\tfanin1\tnumFanouts\n");
    for (int i = 0; i <= nPIs; i++) {
        printf("%d\t\t\t%d\n", i, resultNumFanouts[i]);
    }
    for (int i = nPIs + 1; i < len + nPIs + 1; i++) {
        int lit1 = resultFanin0[i];
        int lit2 = resultFanin1[i];

        printf("%d\t", i);
        printf("%s%d\t", (lit1 & 1) ? "!" : "", lit1 >> 1);
        printf("%s%d\t", (lit2 & 1) ? "!" : "", lit2 >> 1);
        printf("%d\n", resultNumFanouts[i]);
    }
    for (int i = 0; i < nPOs; i++) {
        int lit = resultPOs[i];
        int id = lit >> 1;
        printf("%s%d\n", (lit & 1) ? "!" : "", id);
    }
    printf("#nodes = %d\n", len);
}

#ifdef DEBUG
 void printLevelInfo(int * vNodes, int * vNodesFilter, int levelCount, int len, int nPIs, int nPOs) {
    printf("---Level %d global input list [len = %d]---\n", levelCount, len);
    int lit;
    for (int i = 0; i < len; i++) {
        lit = vNodes[i];
        printf("%s%d\t", dUtils::AigNodeIsComplement(lit) ? "!" : "", dUtils::AigNodeIDDebug(lit, nPIs, nPOs));
    }
    printf("\n");
    printf("---Level %d filter---\n", levelCount);
    for (int i = 0; i < len; i++) {
        printf("%d\t", vNodesFilter[i]);
    }
    printf("\n");
}

void printLevelFilterStats(int * vNodesFilter, int levelCount, int len) {
    int pi = 0, redundant = 0, unique = 0;
    pi = serial::count(serial::device, vNodesFilter, vNodesFilter + len, 0);
    redundant = serial::count(serial::device, vNodesFilter, vNodesFilter + len, -1);
    unique = serial::count(serial::device, vNodesFilter, vNodesFilter + len, 1);

    assert(pi + redundant + unique == len);
    printf("Level %d filter: PI %.2f, redundant %.2f, unique %.2f\n", levelCount, 
          (double)pi / len * 100, (double)redundant / len * 100, (double)unique / len * 100);
}

 void printArray(const int * array, const int len) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx == 0) {
        for (int i = 0; i < len; i++) {
            printf("%d ", array[i]);
        }
        printf("\n");
    }
}

 void printLocalReconstructArray(int * vLocalReconstructArrays, int * vLocalReconstructLens, 
                                           const int * vLocalReconstructLevels, const int nReadyCovers,
                                           const int maxCoverLen, int nPIs, int nPOs) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    int lit;
    if (idx == 0) {
        for (int i = 0; i < nReadyCovers; i++) {
            printf("    Cover: ");
            for (int j = 0; j < vLocalReconstructLens[i]; j++) {
                lit = vLocalReconstructArrays[i * maxCoverLen + j];
                printf("%s%d,%d ", dUtils::AigNodeIsComplement(lit) ? "!" : "", 
                       dUtils::AigNodeIDDebug(lit, nPIs, nPOs), vLocalReconstructLevels[i * maxCoverLen + j]);
            }
            printf("\n");
        }
    }
}

 void printCoverTable(const int * vCoverTable, const int * vCoverTableLinks, const int * vCoverTableLens) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    int checklist[] = {480379, 480394, 480396};
    if (idx == 0) {
        for (int nodeId : checklist) {
            printf("  Cover of %d: ", nodeId);
            int length = vCoverTableLens[nodeId];
            int currRowIdx = nodeId;
            int columnPtr = 0;
            int currLit, currId;
            for (int i = 0; i < length; i++) {
                if (columnPtr == COVER_TABLE_NUM_COLS) {
                    columnPtr = 0;
                    currRowIdx = vCoverTableLinks[currRowIdx];
                }
                currLit = vCoverTable[currRowIdx * COVER_TABLE_NUM_COLS + (columnPtr++)];
                currId = dUtils::AigNodeID(currLit);

                printf("%s%d ", dUtils::AigNodeIsComplement(currLit) ? "!" : "", currId);
            }
            printf("\n");
        }
    }
}

#endif


