#include "Gate.h"

Gate::Gate(tTable* table, size_t funcSer, size_t inputSize) :truthtable(table), truthIdx(funcSer) {
    delaytable.resize(MAX_DTUPLE*inputSize);
    transtable.resize(inputSize+1);
}

void 
Gate::insert_delay(dUnit delay, short iPos, short dPos) {
    delaytable[MAX_DTUPLE*iPos + dPos] = delay;
}

inline const dUnit 
Gate::getDelay(char iPos, char dPos) const {
    return delaytable[MAX_DTUPLE*iPos + dPos];
}

#ifdef GATE_DEBUG
ostream& 
operator<<(ostream& os, Gate& gate) {
    cout << "Input Size: " << gate.truthtable->input_size() << endl;
    cout << "Truth table: "
        << (gate.truthtable) << endl
        << *(gate.truthtable) << endl
        << "Delay table: ";
    for(unsigned short i=0;i<gate.truthtable->input_size();++i)
        for(unsigned short j=0;j<MAX_DTUPLE;++j)
            cout << gate.delaytable[i*MAX_DTUPLE + j] << ' ';
    cout << endl;
    return os;
}
#endif
