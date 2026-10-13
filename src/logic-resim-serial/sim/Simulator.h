#ifndef SIMULATOR_H
#define SIMULATOR_H
#include "Gate.h"
#include <unordered_map>
#define TRUTH_SIZE 1025
const size_t C_PARALLEL_LIMIT = 10000;
struct serial_GATE {
  size_t funcSer;
  Event *iPort[MAX_INPUT_PORT];
  dUnit dTable[MAX_DTABLE];
};
class Simulator {
  tUnit dumpOff;
  vector<char> eval;
  vector<serial_GATE> gates;
  std::unordered_map<size_t, vector<Event>> wires;
public:
  explicit Simulator(tUnit);
  void addEvalMgr(char *, size_t);
  void addTrans(tHistory *, size_t &);
  Event *getTrans(size_t &);
  void popTrans(size_t &);
  void addGateMgr(serial_GATE *, size_t &);
  void simulateBlock(tHistory **, size_t *, size_t[][3]);
  void clearBatch() { wires.clear(); }
  void simulate(Gate *);
  void simulateBlock(vector<Gate *> &);
};
#endif
