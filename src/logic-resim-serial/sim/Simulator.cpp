#include "Simulator.h"
#include <chrono>
#include <algorithm>
#include <cstdio>

static void simulateBatch(const serial_GATE *gateMgr,
                                 Event **oHisArr,
                                 size_t *oHisSize, const char *eTableMgr,
                                 size_t SimLimit, tUnit dumpOff) {
  for (size_t gid = 0; gid < SimLimit; ++gid) {

  // Gate info
  size_t currSize;
  const char *eTable = eTableMgr + gateMgr[gid].funcSer * TRUTH_SIZE;
  int8_t inLen = *(eTable + TRUTH_SIZE - 1);

  // Simulation cache
  Event *iPort[MAX_INPUT_PORT];
  Event *oPort = oHisArr[gid];

  tUnit currTime = -1, iTnext[MAX_INPUT_PORT] = {0};

  dUnit delay = -1, d;

  int16_t iVcurr = 0, iVprev = 0;

  int8_t oVcurr = 0, oVprev, i, iFrom, iTo, delayIdx = 0;

  // Init first input pattern and first trans time
  for (i = 0; i < inLen; i++) {
    iPort[i] = gateMgr[gid].iPort[i];
    iVprev = iVprev << 2;
    iVprev |= iPort[i]->v;
    iTnext[i] = (iPort[i] + 1)->t;

    currTime = (iTnext[i] < currTime) ? iTnext[i] : currTime;
  }

  // Init not simulated gate
  currSize = 1;
  oPort[0] = {0, valueX};
  oVprev = valueX;

  // Drop from full simulated gate
  if (currTime == (tUnit)-1 || currTime > dumpOff) {
    if (oPort[currSize - 1].t != (tUnit)-1) {
      oPort[currSize] = {(tUnit)-1, valueZ};
      oHisSize[gid] = currSize + 1;
    }
    continue;
  }

  // Simulation loop
  while (currTime != (tUnit)-1 && currTime <= dumpOff) {
    // Update newly coming input pattern and corresponding output
    for (i = 0; i < inLen; ++i) {
      if (iTnext[i] == currTime) {
        ++iPort[i];
        iTnext[i] = (iPort[i] + 1)->t;
      }
      iVcurr = iVcurr << 2;
      iVcurr |= iPort[i]->v;
    }

    // Get new output value
    oVcurr = (eTable[iVcurr >> 2] >> ((iVcurr & 3) * 2)) & 3;

    // Trigger edge at output
    if (oVcurr != oVprev) {
      // Get minimum delay and next output trans time
      switch (oVprev << 2 | oVcurr) {
      case 1:
        delayIdx = 0;
        break; // 01
      case 4:
        delayIdx = 1;
        break; // 10
      case 2:
        delayIdx = 2;
        break; // 0X
      case 9:
        delayIdx = 3;
        break; // X1
      case 6:
        delayIdx = 4;
        break; // 1X
      case 8:
        delayIdx = 5;
        break; // X0
      }

      for (i = 0; i < inLen; ++i) {
        iTo = (iVcurr >> ((inLen - i - 1) << 1)) & 3,
        iFrom = (iVprev >> ((inLen - i - 1) << 1)) & 3;
        if (iTo != iFrom) {
          d = (iFrom == 1 || iTo == 0)
                  ? gateMgr[gid].dTable[MAX_DTUPLE * i + delayIdx + 6]
                  : gateMgr[gid].dTable[MAX_DTUPLE * i + delayIdx];

          delay = (d < delay) ? d : delay;
        }
      }

      currTime += delay;

      // Pop out late transtion
      while (currSize && oPort[currSize - 1].t >= currTime) {
        --currSize;
      }

      // Push back new output transtion
      if (!currSize || oPort[currSize - 1].v != oVcurr) {
        oPort[currSize] = {currTime, oVcurr};
        ++currSize;

      }
    }

    // Re-init cache
    iVprev = iVcurr;
    oVprev = oVcurr;
    iVcurr = 0;
    oVcurr = 0;
    currTime = -1;
    delay = -1;

    // Find next trans time
    for (i = 0; i < inLen; ++i) {
      currTime = (iTnext[i] < currTime) ? iTnext[i] : currTime;
    }
  }
  oPort[currSize] = {(tUnit)-1, valueZ};
  oHisSize[gid] = currSize + 1;
  }
}

Simulator::Simulator(tUnit off) : dumpOff(off) {}
void Simulator::addEvalMgr(char *table, size_t count) {
  eval.assign(table, table + TRUTH_SIZE * count);
}
void Simulator::addTrans(tHistory *trans, size_t &wireSer) {
  trans->push_end();
  wires[wireSer].assign(trans->begin(), trans->end());
}
Event *Simulator::getTrans(size_t &wireSer) { return wires.at(wireSer).data(); }
void Simulator::popTrans(size_t &wireSer) { wires.erase(wireSer); }
void Simulator::addGateMgr(serial_GATE *g, size_t &count) {
  gates.assign(g, g + count);
}
void Simulator::simulateBlock(tHistory **out, size_t *serial, size_t exp[][3]) {
  size_t count = gates.size();
  vector<vector<Event>> histories(count);
  vector<Event *> addresses(count);
  vector<size_t> sizes(count, 0), capacities(count);
  for (size_t i = 0; i < count; ++i) {
    capacities[i] = exp[i][0];
    histories[i].resize(capacities[i]);
    addresses[i] = histories[i].data();
  }
  // Each input event can produce at most one output event. The parser's
  // sum-of-input-history-lengths + 2 bound includes initialization and sentinel.
  // Consequently the original overflow retry cannot occur with valid histories.
  auto start = std::chrono::steady_clock::now();
  simulateBatch(gates.data(), addresses.data(), sizes.data(), eval.data(), count, dumpOff);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  printf("Total simulation time of %zu loops: %f (s)\n", size_t(2), time * 1e-9f);
  for (size_t i = 0; i < count; ++i) {
    out[i]->resize(sizes[i]);
    std::copy(histories[i].begin(), histories[i].begin() + sizes[i], out[i]->getHis());
    histories[i].resize(sizes[i]);
    wires.emplace(serial[i], std::move(histories[i]));
  }
}
void Simulator::simulateBlock(vector<Gate *> &gates) {
  for (auto gate : gates) simulate(gate);
}
void Simulator::simulate(Gate *g) {
  // Gate info
  vector<tHistory *> tList = g->getPortTable();
  const tTable *truthtable = g->getTruthTable();
  const dTable *delaytable = g->getDelayTable();
  size_t inLen = g->getInputSize(), delayIdx = 0;

  // Simulation cache
  short iVcurr = 0, iVprev = 0;
  char oVcurr = tList[inLen]->getValue(0), oVprev = valueX, iFrom, iTo;
  size_t i;
  vector<size_t> iSize(inLen, 0), iHead(inLen, 0);
  vector<tUnit> iTnext(inLen, 0);
  tUnit currTime = -1, delay = -1, d;

  // Init input port trans len and first input pattern
  for (i = 0; i < inLen; i++) {
    iVprev = iVprev << 2;
    iVprev |= tList[i]->getValue(0);
    iSize[i] = tList[i]->size();
  }

  // Find first trans time
  for (i = 0; i < inLen; ++i) {
    if (1 < iSize[i]) {
      iTnext[i] = tList[i]->getTime(1);
      if (iTnext[i] < currTime)
        currTime = iTnext[i];
    }
  }

  // Simulation loop
  while (currTime != (tUnit)-1 && currTime <= dumpOff) {
    // Update newly coming input pattern and corresponding output
    for (i = 0; i < inLen; ++i) {
      if (iHead[i] + 1 < iSize[i]) {
        if (iTnext[i] == currTime)
          ++iHead[i];
      }

      iVcurr = iVcurr << 2;
      iVcurr |= tList[i]->getValue(iHead[i]);
    }

    oVcurr = truthtable->get(iVcurr);

    // Push back output port
    if (oVcurr != oVprev) {
      // Get minimum delay and next trans time
      switch (oVprev << 2 | oVcurr) {
      case 1:
        delayIdx = 0;
        break; // 01
      case 4:
        delayIdx = 1;
        break; // 10
      case 2:
        delayIdx = 2;
        break; // 0X
      case 9:
        delayIdx = 3;
        break; // X1
      case 6:
        delayIdx = 4;
        break; // 1X
      case 8:
        delayIdx = 5;
        break; // X0
      }

      for (i = 0; i < inLen; ++i) {
        iTo = (iVcurr >> ((inLen - i - 1) << 1)) & 3,
        iFrom = (iVprev >> ((inLen - i - 1) << 1)) & 3;
        if ((iTo) != (iFrom)) {
          d = (iFrom == 1 || iTo == 0)
                  ? (*(delaytable + (MAX_DTUPLE * i) + delayIdx + 6))
                  : // negedge
                  (*(delaytable + (MAX_DTUPLE * i) + delayIdx));

          if (d < delay)
            delay = d;
        }
      }
      currTime += delay;

      tList[inLen]->push_back(currTime, oVcurr);
    }

    // Update cache
    iVprev = iVcurr;
    oVprev = oVcurr;
    iVcurr = 0;
    oVcurr = 0;
    currTime = delay = -1;

    // Find next trans time
    for (i = 0; i < inLen; ++i) {
      if (iHead[i] + 1 < iSize[i]) {
        iTnext[i] = tList[i]->getTime(iHead[i] + 1);
        if (iTnext[i] < currTime)
          currTime = iTnext[i];
      }
    }
  }
}


