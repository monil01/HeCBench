#include "serial_ops.h"
#pragma once

#include <cassert>

#define NUM_BLOCKS(n, block_size) (((n) + (block_size) - 1) / (block_size))
#define THREAD_PER_BLOCK 128


using uint64 = unsigned long long int;
using uint32 = unsigned int;


template <class... T>
constexpr bool always_false = false;

inline int AigNodeID(int lit) {return lit >> 1;}
inline int AigNodeIsComplement(int lit) {return lit & 1;}
inline unsigned invertConstTrueFalse(unsigned lit) {
    
    return lit < 2 ? 1 - lit : lit;
}


namespace dUtils {

  inline int AigNodeID(int lit) {return lit >> 1;}
  inline int AigNodeIsComplement(int lit) {return lit & 1;}
  inline int AigIsNode(int nodeId, int nPIs) {return nodeId > nPIs;} 
  inline int AigIsPIConst(int nodeId, int nPIs) {return nodeId <= nPIs;}
  inline int AigNodeLitCond(int nodeId, int complement) {
    return (int)(((unsigned)nodeId << 1) | (unsigned)(complement != 0));
}
  inline int AigNodeNotCond(int lit, int complement) {
    return (int)((unsigned)lit ^ (unsigned)(complement != 0));
}
  inline int AigNodeNot(int lit) {return lit ^ 1;}
  inline int AigNodeIDDebug(int lit, int nPIs, int nPOs) {
    int id = dUtils::AigNodeID(lit);
    return dUtils::AigIsNode(id, nPIs) ? (id + nPOs) : id;
}
  inline int TruthWordNum(int nVars) {return nVars <= 5 ? 1 : (1 << (nVars - 5));}
  inline int Truth6WordNum(int nVars) {return nVars <= 6 ? 1 : (1 << (nVars - 6));}


template <typename ValueT, typename MaskT>
struct getValueFilteredByMask {
    const MaskT maskTrue;

    getValueFilteredByMask() : maskTrue(1) {}
    getValueFilteredByMask(MaskT _maskTrue) : maskTrue(_maskTrue) {}
    
     
    ValueT operator()(const serial::tuple<ValueT, MaskT> &elem) const { 
        return serial::get<1>(elem) == maskTrue ? serial::get<0>(elem) : 0;
    }
};

template <typename IdT, typename LevelT>
struct decreaseLevelIds {
     
    bool operator()(const serial::tuple<IdT, LevelT> &e1, const serial::tuple<IdT, LevelT> &e2) const {
        return serial::get<1>(e1) == serial::get<1>(e2) ? 
            (serial::get<0>(e1) > serial::get<0>(e2)) : (serial::get<1>(e1) > serial::get<1>(e2));
        
    }
};

template <typename IdT, typename LevelT>
struct decreaseLevels {
     
    bool operator()(const serial::tuple<IdT, LevelT> &e1, const serial::tuple<IdT, LevelT> &e2) const {
        return serial::get<1>(e1) > serial::get<1>(e2);
    }
};

template <typename IdT, typename LevelT>
struct decreaseLevelsPerm {
     
    bool operator()(const serial::tuple<IdT, LevelT, int> &e1, const serial::tuple<IdT, LevelT, int> &e2) const {
        return serial::get<1>(e1) == serial::get<1>(e2) ? 
            (serial::get<2>(e1) > serial::get<2>(e2)) : (serial::get<1>(e1) > serial::get<1>(e2));
    }
};

template <typename T>
struct isMinusOne { 
     
    bool operator()(const T &elem) {
        return elem == -1;
    }
};

template <typename T>
struct isOne { 
     
    bool operator()(const T &elem) {
        return elem == 1;
    }
};

template <typename T>
struct isNotOne { 
     
    bool operator()(const T &elem) {
        return elem != 1;
    }
};

template <typename T, T val>
struct equalsVal {
     
    bool operator()(const T &elem) {
        return elem == val;
    }
};

template <typename T, T val>
struct notEqualsVal {
     
    bool operator()(const T &elem) {
        return elem != val;
    }
};

template <typename T, T val>
struct greaterThanVal {
     
    bool operator()(const T &elem) {
        return elem > val;
    }
};

template <typename T, T val>
struct greaterThanEqualsValInt {
     
    int operator()(const T &elem) {
        return (elem >= val ? 1 : 0);
    }
};

template <typename T, T val>
struct lessThanVal {
     
    bool operator()(const T &elem) {
        return elem < val;
    }
};

struct sameNodeID {
     
    bool operator()(const int &lhs, const int &rhs) const {
        return (lhs >> 1) == (rhs >> 1);
    }
};

template <typename T>
struct isNodeLit {
    const int nPIs;

    isNodeLit() = delete;
    isNodeLit(const int _nPIs) : nPIs(_nPIs) {}

     
    bool operator()(const T &elem) {
        return (elem >> 1) > nPIs;
    }
};

template <typename T>
struct isPIConstLit {
    const int nPIs;

    isPIConstLit() = delete;
    isPIConstLit(const int _nPIs) : nPIs(_nPIs) {}

     
    bool operator()(const T &elem) {
        return (elem >> 1) <= nPIs;
    }
};

struct getNodeID {
     
    int operator()(const int elem) {
        return elem >> 1;
    }
};

const int AigConst1 = 0;
const int AigConst0 = 1;
} 


#define gpuErrchk(ans) checkStatus(ans)
#define gpuChkStackOverflow(ans) checkStatus(ans)
#define cdpErrchk(ans) checkStatus(ans)
