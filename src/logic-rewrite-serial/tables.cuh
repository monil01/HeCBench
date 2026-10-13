#include "serial_ops.h"
#pragma once






namespace VecVecLink {

template <typename T, int TABLE_NUM_ROWS, int TABLE_NUM_COLS>
 inline void writeElem(T * vTable, int * vLinks, int * pnNextRow, 
                                          int * pCurrRow, int * pCurrCol, const T elem, int * pCounter = NULL) {
    if (*pCurrCol == TABLE_NUM_COLS) {
        
        int lastRow = *pCurrRow;
        *pCurrRow = sequentialAdd(pnNextRow, 1);
        assert(*pCurrRow < TABLE_NUM_ROWS);
        vLinks[lastRow] = *pCurrRow;
        vLinks[*pCurrRow] = 0;
        *pCurrCol = 0;
    }
    vTable[(*pCurrRow) * TABLE_NUM_COLS + (*pCurrCol)] = elem;
    (*pCurrCol)++;
    
    if (pCounter != NULL)
        (*pCounter)++;
}

template <typename T, int TABLE_NUM_ROWS, int TABLE_NUM_COLS>
 inline T readElem(T * vTable, int * vLinks, int * pCurrRow, int * pCurrCol) {
    if (*pCurrCol == TABLE_NUM_COLS) {
        
        *pCurrCol = 0;
        *pCurrRow = vLinks[*pCurrRow];
    }
    return vTable[(*pCurrRow) * TABLE_NUM_COLS + (*pCurrCol)++];
}

} 






namespace Table {





template <typename T, int TABLE_NUM_COLS>
 void gatherTableToConsecutive(const T * vTable, const int * vTableLens, 
                                         const int * vIndices, const int * vRanges, 
                                         T * vArray, int nIndices) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < nIndices) {
        int nodeId = vIndices[idx];
        const T * vTableEntry = &vTable[nodeId * TABLE_NUM_COLS];
        int startIdx = (idx == 0 ? 0 : vRanges[idx - 1]);
        int length = vTableLens[nodeId];

        assert(length == vRanges[idx] - startIdx);

        for (int i = 0; i < length; i++) {
            vArray[startIdx + i] = vTableEntry[i];
        }
    }
}

} 
