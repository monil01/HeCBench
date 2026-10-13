#include "serial_ops.h"
#pragma once

namespace sop {

struct Sop {
    int nLits;
    int nCubes;
    unsigned * pCubes;
};



const int ISOP_FACTOR_MEM_CAP = 1 << 13;


} 







namespace subgUtil {

  inline void unbindAndNodeKeyFlag(const uint64 key, int * lit1, int * lit2, int * pfComp) {
    
    *pfComp = (int)(key & 1UL);
    *lit2 = (int)((key & 0xffffffffUL) >> 1);
    *lit1 = (int)(key >> 32);
}

  inline uint64 formAndNodeKeyFlag(const int lit1, const int lit2, const int fComp) {
    
    assert(lit1 >= 0 && lit2 >= 0 && (fComp == 0 || fComp == 1) && lit1 <= lit2);
    uint32 uLit1 = (uint32)lit1;
    uint32 uLit2 = (uint32)lit2;
    uint64 key = ((uint64)uLit1) << 32 | (uLit2 << 1 | (uint32)fComp);
    return key;
}


template <int nCap>
struct Subg {
    static_assert(nCap <= (1 << 9), "The capacity of Subg should be no larger than 512!\n");

      inline void createConst0() { createSingleExistingVar(1); }
      inline void createConst1() { createSingleExistingVar(0); }

      inline void createSingleExistingVar(int realLit) {
        
        
        

        
        pArray[nSize++] = formAndNodeKeyFlag(realLit, realLit, dUtils::AigNodeIsComplement(realLit));
    }

      inline int addNodeAnd(int lit0, int lit1) {
        assert(nSize < nCap);
        if (lit0 > lit1) {
            int temp;
            temp = lit0, lit0 = lit1, lit1 = temp;
        }
        pArray[nSize++] = formAndNodeKeyFlag(lit0, lit1, 0);
        
        return dUtils::AigNodeLitCond(nSize - 1, 0);
    }

      inline int addNodeOr(int lit0, int lit1) {
        assert(nSize < nCap);
        if (lit0 > lit1) {
            int temp;
            temp = lit0, lit0 = lit1, lit1 = temp;
        }
        
        if (dUtils::AigNodeNot(lit0) > dUtils::AigNodeNot(lit1))
            printf("%d %d\n", lit0, lit1);
        pArray[nSize++] = formAndNodeKeyFlag(dUtils::AigNodeNot(lit0), dUtils::AigNodeNot(lit1), 1);
        
        return dUtils::AigNodeLitCond(nSize - 1, 1);
    }

      inline int isConst() {
        int lit0, lit1, fComp;
        unbindAndNodeKeyFlag(pArray[nSize - 1], &lit0, &lit1, &fComp);
        return dUtils::AigNodeID(lit0) == 0 && lit0 == lit1 && fComp == dUtils::AigNodeIsComplement(lit0);
    }

    int nSize = 0;
    uint64 pArray[nCap];
};

 inline int cubeHasLit(unsigned uCube, int i) { return (uCube & (unsigned)(1<<i)) > 0; }
 inline unsigned cubeSetLit(unsigned uCube, int i) { return uCube | (unsigned)(1<<i); }
 inline unsigned cubeRemLit(unsigned uCube, int i) { return uCube & ~(unsigned)(1<<i); }

 inline int cubeContains(unsigned uLarge, unsigned uSmall) { return (uLarge & uSmall) == uSmall; }
 inline unsigned cubeSharp(unsigned uCube, unsigned uMask) { return uCube & ~uMask; }

 inline int cubeIsMarked(unsigned uCube) { return cubeHasLit(uCube, 31); }
 inline unsigned cubeMark(unsigned uCube) { return cubeSetLit(uCube, 31); }
 inline unsigned cubeUnmark(unsigned uCube) { return cubeRemLit(uCube, 31); }

}; 
