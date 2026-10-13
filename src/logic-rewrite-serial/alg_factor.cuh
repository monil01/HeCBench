#include "serial_ops.h"
#pragma once
#include "sop.cuh"
#include "vectors.cuh"
#include "truth_utils.cuh"

namespace sop {

const int SUBG_CAP = MAX_SUBG_SIZE;



 inline 
int sopFactorRec(Sop * cSop, int nLits, VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem, 
                 subgUtil::Subg<SUBG_CAP> * subg);
 inline 
int sopFactorLFRec(Sop * cSop, Sop * cSimple, int nLits, VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem, 
                   subgUtil::Subg<SUBG_CAP> * subg);

 inline 
void sopCreateInverse(Sop * cResult, unsigned * vInput, int nInputCubes, 
                      VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem) {
    unsigned uCube, uMask = 0;
    
    cResult->nCubes = 0;
    cResult->pCubes = vecsMem->fetch(nInputCubes);

    for (int i = 0; i < nInputCubes; i++){
        uCube = vInput[i];
        uMask = ((uCube | (uCube >> 1)) & 0x55555555);
        uMask |= (uMask << 1);
        cResult->pCubes[cResult->nCubes++] = uCube ^ uMask;
    }
}











 inline unsigned sopCommonCube(Sop * cSop) {
    unsigned uMask;
    int i;
    uMask = ~(unsigned)0;
    
    for (i = 0; i < cSop->nCubes; i++)
        uMask &= cSop->pCubes[i];
    return uMask;
}

 inline void sopMakeCubeFree(Sop * cSop) {
    unsigned uMask;
    int i;
    uMask = sopCommonCube(cSop);
    if ( uMask == 0 )
        return;
    
    
    for (i = 0; i < cSop->nCubes; i++)
        cSop->pCubes[i] = subgUtil::cubeSharp(cSop->pCubes[i], uMask);
        
}

 inline void sopDivideByLiteralQuo(Sop * cSop, int iLit) {
    int i, k = 0;
    
    for (i = 0; i < cSop->nCubes; i++)
        if (subgUtil::cubeHasLit(cSop->pCubes[i], iLit))
            cSop->pCubes[k++] = subgUtil::cubeRemLit(cSop->pCubes[i], iLit);
    cSop->nCubes = k;
}

 inline int sopWorstLiteral(Sop * cSop, int nLits) {
    int i, k, iMin, nLitsMin, nLitsCur;
    int fUseFirst = 1;

    
    iMin = -1;
    nLitsMin = 1000000;
    for (i = 0; i < nLits; i++) {
        
        nLitsCur = 0;
        
        for (k = 0; k < cSop->nCubes; k++)
            if (subgUtil::cubeHasLit(cSop->pCubes[k], i))
                nLitsCur++;
        
        if (nLitsCur < 2)
            continue;
        
        if (fUseFirst) {
            if (nLitsMin > nLitsCur) {
                nLitsMin = nLitsCur;
                iMin = i;
            }
        }
        else {
            if (nLitsMin >= nLitsCur) {
                nLitsMin = nLitsCur;
                iMin = i;
            }
        }
    }
    if (nLitsMin < 1000000)
        return iMin;
    return -1;
}

 inline void sopDivisorZeroKernelRec(Sop * cSop, int nLits) {
    int iLit;
    
    iLit = sopWorstLiteral(cSop, nLits);
    if ( iLit == -1 )
        return;
    
    sopDivideByLiteralQuo(cSop, iLit); 
    sopMakeCubeFree(cSop);             
    
    sopDivisorZeroKernelRec(cSop, nLits);    
}

 inline 
void sopDup(Sop * cResult, Sop * cSop, VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem) {
    int i;
    
    cResult->nCubes = 0;
    cResult->pCubes = vecsMem->fetch(cSop->nCubes);
    
    
    for (i = 0; i < cSop->nCubes; i++)
        
        cResult->pCubes[cResult->nCubes++] = cSop->pCubes[i];
}

 inline int sopAnyLiteral(Sop * cSop, int nLits) {
    int i, k, nLitsCur;
    
    for (i = 0; i < nLits; i++) {
        
        nLitsCur = 0;
        for (k = 0; k < cSop->nCubes; k++)
            if (subgUtil::cubeHasLit(cSop->pCubes[k], i))
                nLitsCur++;
        if (nLitsCur > 1)
            return i;
    }
    return -1;
}

 inline
int sopDivisor(Sop * cResult, Sop * cSop, int nLits, VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem) {
    if (cSop->nCubes <= 1)
        return 0;
    if (sopAnyLiteral(cSop, nLits) == -1)
        return 0;
    
    sopDup(cResult, cSop, vecsMem);
    
    sopDivisorZeroKernelRec(cResult, nLits);
    assert(cResult->nCubes > 0);
    return 1;
}



 inline
int sopFactorTrivialCubeRec(unsigned uCube, int nStart, int nFinish, subgUtil::Subg<SUBG_CAP> * subg) {
    
    int eNode1, eNode2;
    int i, iLit = -1, nLits, nLits1;
    assert(uCube);
    
    nLits = 0;
    for (i = nStart; i < nFinish; i++)
        if (subgUtil::cubeHasLit(uCube, i)) {
            iLit = i;
            nLits++;
        }
    assert(iLit != -1);
    
    if (nLits == 1) {
        
        return iLit;
    }
        
    
    nLits1 = nLits/2;
    
    
    nLits = 0;
    for (i = nStart; i < nFinish; i++)
        if (subgUtil::cubeHasLit(uCube, i)) {
            if (nLits == nLits1)
                break;
            nLits++;
        }
    
    eNode1 = sopFactorTrivialCubeRec(uCube, nStart, i, subg);
    eNode2 = sopFactorTrivialCubeRec(uCube, i, nFinish, subg);
    return subg->addNodeAnd(eNode1, eNode2);
}

 inline
int sopFactorTrivialRec(unsigned * pCubes, int nCubes, int nLits, subgUtil::Subg<SUBG_CAP> * subg) {
    
    int eNode1, eNode2;
    int nCubes1, nCubes2;
    if (nCubes == 1)
        return sopFactorTrivialCubeRec(pCubes[0], 0, nLits, subg);
    
    nCubes1 = nCubes/2;
    nCubes2 = nCubes - nCubes1;

    
    eNode1 = sopFactorTrivialRec(pCubes,           nCubes1, nLits, subg);
    eNode2 = sopFactorTrivialRec(pCubes + nCubes1, nCubes2, nLits, subg);
    return subg->addNodeOr(eNode1, eNode2);
}


 inline
void sopDivideByCube(Sop * cSop, Sop * cDiv, Sop * vQuo, Sop * vRem, 
                     VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem) {
    unsigned uCube, uDiv;
    int i;
    
    assert(cDiv->nCubes == 1);
    uDiv = cDiv->pCubes[0];
    
    vQuo->nCubes = 0;
    vQuo->pCubes = vecsMem->fetch(cSop->nCubes);
    vRem->nCubes = 0;
    vRem->pCubes = vecsMem->fetch(cSop->nCubes);
    
    for (i = 0; i < cSop->nCubes; i++) {
        uCube = cSop->pCubes[i];
        if (subgUtil::cubeContains(uCube, uDiv))
            
            vQuo->pCubes[vQuo->nCubes++] = subgUtil::cubeSharp(uCube, uDiv);
        else
            
            vRem->pCubes[vRem->nCubes++] = uCube;
    }
}

 inline
void sopDivideInternal(Sop * cSop, Sop * cDiv, Sop * vQuo, Sop * vRem, 
                       VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem) {
    unsigned uCube, uDiv;
    unsigned uCube2 = 0; 
    unsigned uDiv2, uQuo;
    int i, i2, k, k2, nCubesRem;
    assert(cSop->nCubes >= cDiv->nCubes);
    
    if (cDiv->nCubes == 1) {
        sopDivideByCube(cSop, cDiv, vQuo, vRem, vecsMem);
        return;
    }
    
    vQuo->nCubes = 0;
    vQuo->pCubes = vecsMem->fetch(cSop->nCubes / cDiv->nCubes);
    
    
    
    for (i = 0; i < cSop->nCubes; i++) {
        uCube = cSop->pCubes[i];
        
        if (subgUtil::cubeIsMarked(uCube))
            continue;
        
        uDiv = ~0;
        
        for (k = 0; k < cDiv->nCubes; k++) {
            uDiv = cDiv->pCubes[k];
            if (subgUtil::cubeContains(uCube, uDiv))
                break;
        }
        
        if (k == cDiv->nCubes)
            continue;
        
        uQuo = subgUtil::cubeSharp(uCube, uDiv);
        
        uDiv2 = ~0;
        
        for (k2 = 0; k2 < cDiv->nCubes; k2++) {
            uDiv2 = cDiv->pCubes[k2];
            if (k2 == k) continue;
            
            
            for (i2 = 0; i2 < cSop->nCubes; i2++) {
                uCube2 = cSop->pCubes[i2];
                
                if (subgUtil::cubeIsMarked(uCube2))
                    continue;
                
                if (subgUtil::cubeContains(uCube2, uDiv2) && uQuo == subgUtil::cubeSharp(uCube2, uDiv2))
                    break;
            }
            
            if (i2 == cSop->nCubes)
                break;
        }
        
        if (k2 != cDiv->nCubes)
            continue;
        
        
        vQuo->pCubes[vQuo->nCubes++] = uQuo;

        
        
        cSop->pCubes[i] = subgUtil::cubeMark(uCube);
        
        
        for (k2 = 0; k2 < cDiv->nCubes; k2++) {
            uDiv2 = cDiv->pCubes[k2];
            if (k2 == k) continue;
            
            
            for (i2 = 0; i2 < cSop->nCubes; i2++) {
                uCube2 = cSop->pCubes[i2];
                
                if (subgUtil::cubeIsMarked(uCube2))
                    continue;
                
                if (subgUtil::cubeContains(uCube2, uDiv2) && uQuo == subgUtil::cubeSharp(uCube2, uDiv2))
                    break;
            }
            assert(i2 < cSop->nCubes);
            
            
            
            cSop->pCubes[i2] = subgUtil::cubeMark(uCube2);
        }
    }
    
    nCubesRem = cSop->nCubes - vQuo->nCubes * cDiv->nCubes;
    
    vRem->nCubes = 0;
    vRem->pCubes = vecsMem->fetch(nCubesRem);
    
    
    
    for (i = 0; i < cSop->nCubes; i++) {
        uCube = cSop->pCubes[i];
        if (!subgUtil::cubeIsMarked(uCube)) {
            
            vRem->pCubes[vRem->nCubes++] = uCube;
            continue;
        }
        
        cSop->pCubes[i] = subgUtil::cubeUnmark(uCube);
    }
    assert(nCubesRem == vRem->nCubes);
}

 inline int sopBestLiteral(Sop * cSop, int nLits, unsigned uMask) {
    int i, k, iMax, nLitsMax, nLitsCur;
    int fUseFirst = 1;

    
    iMax = -1;
    nLitsMax = -1;
    for (i = 0; i < nLits; i++) {
        if (!subgUtil::cubeHasLit(uMask, i))
            continue;
        
        nLitsCur = 0;
        
        for (k = 0; k < cSop->nCubes; k++)
            if (subgUtil::cubeHasLit(cSop->pCubes[k], i))
                nLitsCur++;
        
        if (nLitsCur < 2)
            continue;
        
        if (fUseFirst) {
            if (nLitsMax < nLitsCur) {
                nLitsMax = nLitsCur;
                iMax = i;
            }
        } else {
            if (nLitsMax <= nLitsCur) {
                nLitsMax = nLitsCur;
                iMax = i;
            }
        }
    }
    if (nLitsMax >= 0)
        return iMax;
    return -1;
}

 inline 
void sopBestLiteralCover(Sop * cResult, Sop * cSop, unsigned uCube, int nLits, 
                         VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem) {
    int iLitBest;
    
    iLitBest = sopBestLiteral(cSop, nLits, uCube);
    
    cResult->nCubes = 0;
    cResult->pCubes = vecsMem->fetch(1);
    
    
    cResult->pCubes[cResult->nCubes++] = subgUtil::cubeSetLit(0, iLitBest);
}

 inline 
void sopCommonCubeCover(Sop * cResult, Sop * cSop, VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem) {
    assert(cSop->nCubes > 0);
    cResult->nCubes = 0;
    cResult->pCubes = vecsMem->fetch(1);
    
    cResult->pCubes[cResult->nCubes++] = sopCommonCube(cSop);
}

 inline
int sopFactorRec(Sop * cSop, int nLits, VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem, 
                 subgUtil::Subg<SUBG_CAP> * subg) {
    Sop Div, Quo, Rem, Com;
    Sop * cDiv = &Div, * cQuo = &Quo, * cRem = &Rem, * cCom = &Com;
    int eNodeDiv, eNodeQuo, eNodeRem, eNodeAnd;

    assert(cSop->nCubes > 0);

    
    if (!sopDivisor(cDiv, cSop, nLits, vecsMem))
        return sopFactorTrivialRec(cSop->pCubes, cSop->nCubes, nLits, subg);
    
    
    sopDivideInternal(cSop, cDiv, cQuo, cRem, vecsMem);

    
    assert(cQuo->nCubes > 0);
    if (cQuo->nCubes == 1)
        return sopFactorLFRec(cSop, cQuo, nLits, vecsMem, subg);
    
    
    sopMakeCubeFree(cQuo);

    
    sopDivideInternal(cSop, cQuo, cDiv, cRem, vecsMem);

    
    
    if (sopCommonCube(cDiv) == 0) {
        eNodeDiv = sopFactorRec(cDiv, nLits, vecsMem, subg);
        eNodeQuo = sopFactorRec(cQuo, nLits, vecsMem, subg);
        eNodeAnd = subg->addNodeAnd(eNodeDiv, eNodeQuo);
        if (cRem->nCubes == 0)
            return eNodeAnd;
        eNodeRem = sopFactorRec(cRem, nLits, vecsMem, subg);
        return subg->addNodeOr(eNodeAnd, eNodeRem);
    }

    
    sopCommonCubeCover(cCom, cDiv, vecsMem);

    
    return sopFactorLFRec(cSop, cCom, nLits, vecsMem, subg);
}

 inline
int sopFactorLFRec(Sop * cSop, Sop * cSimple, int nLits, VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem, 
                   subgUtil::Subg<SUBG_CAP> * subg) {
    Sop Div, Quo, Rem;
    Sop * cDiv = &Div, * cQuo = &Quo, * cRem = &Rem;
    int eNodeDiv, eNodeQuo, eNodeRem, eNodeAnd;
    assert(cSimple->nCubes == 1);
    
    sopBestLiteralCover(cDiv, cSop, cSimple->pCubes[0], nLits, vecsMem);
    
    sopDivideByCube(cSop, cDiv, cQuo, cRem, vecsMem);
    
    eNodeDiv = sopFactorTrivialCubeRec(cDiv->pCubes[0], 0, nLits, subg);
    
    eNodeQuo = sopFactorRec(cQuo, nLits, vecsMem, subg);
    eNodeAnd = subg->addNodeAnd(eNodeDiv, eNodeQuo);
    if (cRem->nCubes == 0)
        return eNodeAnd;
    eNodeRem = sopFactorRec(cRem, nLits, vecsMem, subg);
    return subg->addNodeOr(eNodeAnd, eNodeRem);
}

 inline
void sopFactor(unsigned * vCover, int nCoverSize, int fCompl, const int * vCuts, int nVars, 
               VecsMem<unsigned, ISOP_FACTOR_MEM_CAP> * vecsMem, 
               subgUtil::Subg<SUBG_CAP> * subg) {
    
    
    
    

    Sop sop, * cSop = &sop;
    int eRoot;
    assert(nVars < 16);

    
    subg->nSize = nVars;

    
    if (nCoverSize == 0) {
        if (fCompl)
            subg->createConst1();
        else
            subg->createConst0();
        return;
    }
    if (nCoverSize == 1 && vCover[0] == 0) {
        if (fCompl)
            subg->createConst0();
        else
            subg->createConst1();
        return;
    }
    
    sopCreateInverse(cSop, vCover, nCoverSize, vecsMem);
    
    eRoot = sopFactorRec(cSop, 2 * nVars, vecsMem, subg);

    
    
    
    
    
    
    
    

    
    if (dUtils::AigNodeID(eRoot) < nVars) {
        
        
        assert(subg->nSize == nVars);
        subg->createSingleExistingVar(
            dUtils::AigNodeLitCond(vCuts[dUtils::AigNodeID(eRoot)], 
                                   dUtils::AigNodeIsComplement(eRoot) != fCompl)
        );
        return;
    }

    
    
    if (fCompl) {
        uint64 rootNode = subg->pArray[subg->nSize - 1];
        int lit0, lit1, fCompRoot;
        subgUtil::unbindAndNodeKeyFlag(rootNode, &lit0, &lit1, &fCompRoot);
        subg->pArray[subg->nSize - 1] = subgUtil::formAndNodeKeyFlag(lit0, lit1, 1 - fCompRoot);
    }
}

} 
