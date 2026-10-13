// Independent validation executable: no benchmark headers or implementation.
// Uses text truth tables and a priority queue instead of packed lookup and
// minimum-next-time scans. Compares integer SAIF residence times exactly.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <queue>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
using Time = uint64_t;
struct Sample { Time time; unsigned value; };
using History = std::vector<Sample>;
struct Net { std::string name; std::shared_ptr<History> history; bool dumped = false; };
struct Function { size_t inputs; std::string values; };
struct GateSpec { size_t function, output; std::vector<size_t> inputs; std::vector<uint32_t> delays; };
static unsigned decode(char c) { return c=='0' ? 0 : c=='1' ? 1 : c=='x' ? 2 : 3; }
static void insert(History &h, Time t, unsigned v) {
  while (!h.empty() && h.back().time >= t) h.pop_back();
  if (h.empty() || h.back().value != v) h.push_back({t,v});
}
static History evaluate(const GateSpec &g, const Function &f,
                        const std::vector<std::shared_ptr<History>> &histories, Time off) {
  using Arrival = std::tuple<Time, size_t, size_t>;
  std::priority_queue<Arrival, std::vector<Arrival>, std::greater<Arrival>> arrivals;
  std::vector<unsigned> values;
  for (size_t p=0; p<g.inputs.size(); ++p) {
    auto &h=*histories.at(g.inputs[p]);
    values.push_back(h.at(0).value);
    if (h.size()>1) arrivals.emplace(h[1].time,p,1);
  }
  History result{{0,2}};
  unsigned priorOutput=2;
  const int edge[3][3]={{-1,0,2},{1,-1,4},{5,3,-1}};
  while (!arrivals.empty() && std::get<0>(arrivals.top())<=off) {
    Time time=std::get<0>(arrivals.top());
    if (time==std::numeric_limits<Time>::max()) break;
    auto previous=values;
    do {
      auto [t,p,k]=arrivals.top(); arrivals.pop();
      const auto &h=*histories.at(g.inputs[p]);
      values[p]=h[k].value;
      if (++k<h.size()) arrivals.emplace(h[k].time,p,k);
    } while (!arrivals.empty() && std::get<0>(arrivals.top())==time);
    size_t address=0;
    for (auto v:values) address=address*4+v;
    unsigned output=f.values.at(address)-'0';
    if (output!=priorOutput) {
      if (priorOutput>2 || output>2) throw std::runtime_error("Undefined source Z output edge");
      uint32_t delay=std::numeric_limits<uint32_t>::max();
      for (size_t p=0;p<values.size();++p) if (values[p]!=previous[p]) {
        size_t slot=p*12+edge[priorOutput][output];
        if (previous[p]==1 || values[p]==0) slot+=6;
        delay=std::min(delay,g.delays.at(slot));
      }
      insert(result,time+delay,output);
    }
    priorOutput=output;
  }
  return result;
}
int main(int argc,char **argv) {
  try {
    if (argc!=6) throw std::runtime_error("Usage: check_accuracy intermediate vcd on off result.saif");
    Time on=std::stoull(argv[3]), off=std::stoull(argv[4]);
    std::ifstream saif(argv[5]);
    if (!saif) throw std::runtime_error("Cannot open SAIF");
    std::unordered_map<std::string,std::array<Time,3>> actual;
    std::regex durations(R"rx(\(T0 ([0-9]+)\) \(T1 ([0-9]+)\) \(TX ([0-9]+)\))rx");
    std::string line,prior;
    while (std::getline(saif,line)) {
      std::smatch m;
      if (std::regex_match(line,m,durations)) {
        if (!actual.emplace(prior.substr(1),std::array<Time,3>{std::stoull(m[1]),std::stoull(m[2]),std::stoull(m[3])}).second)
          throw std::runtime_error("Duplicate SAIF net");
      }
      prior=line;
    }
    std::ifstream input(argv[1]);
    size_t count,ni,no,assignments,nf,blocks,startCPU;
    input>>count>>ni>>no>>assignments>>nf>>blocks>>startCPU;
    if (!input) throw std::runtime_error("Cannot read netlist header");
    std::vector<Function> functions(nf);
    for(auto &f:functions) input>>f.inputs>>f.values;
    std::vector<std::shared_ptr<History>> histories(count);
    for(auto &h:histories) h=std::make_shared<History>(History{{0,2}});
    for(size_t a=0;a<assignments;++a) {
      size_t l,r; input>>l>>r;
      if(r<4) insert(*histories.at(l-4),0,r);
      else histories.at(l-4)=histories.at(r-4);
    }
    std::vector<Net> nets;
    std::unordered_map<std::string,std::vector<size_t>> buses;
    size_t serial=0;
    for(size_t w=0;w<ni+no;++w) {
      size_t width,msb=0,lsb=0; std::string name;
      input>>width>>name;
      if(width>1) input>>msb>>lsb;
      std::vector<size_t> members;
      for(size_t bit=0;bit<width;++bit) {
        auto bitname=name;
        if(width>1) bitname+="\\["+std::to_string(msb>lsb?msb-bit:msb+bit)+"\\]";
        nets.push_back({bitname,histories.at(serial),false});
        members.push_back(serial++);
      }
      if(w<ni) buses.emplace(name,members);
    }
    std::ifstream waveform(argv[2]);
    std::unordered_map<std::string,std::vector<size_t>> symbols;
    Time time=0; bool dumping=false;
    while(std::getline(waveform,line)) {
      if(line.rfind("$var ",0)==0) {
        std::istringstream row(line); std::string tag,type,symbol,name; size_t width;
        row>>tag>>type>>width>>symbol>>name;
        symbols.emplace(symbol,buses.at(name));
      } else if(line=="$dumpvars") dumping=true;
      else if(dumping && !line.empty() && line[0]=='#') {
        time=std::stoull(line.substr(1));
        if(time>off) break;
      } else if(dumping && !line.empty() && line[0]!='$') {
        std::string symbol,bits;
        if(line[0]=='b') {
          size_t space=line.find(' ');
          bits=line.substr(1,space-1); symbol=line.substr(space+1);
        } else { bits=line.substr(0,1); symbol=line.substr(1); }
        const auto &members=symbols.at(symbol);
        if(bits.size()>members.size()) throw std::runtime_error("VCD width mismatch");
        char extend=bits[0]=='1'?'0':bits[0];
        bits=std::string(members.size()-bits.size(),extend)+bits;
        for(size_t p=0;p<members.size();++p) insert(*histories.at(members[p]),time,decode(bits[p]));
      }
    }
    size_t checked=0,gates=0,batchGates=0,cpuGates=0;
    auto check=[&](size_t id) {
      auto &net=nets.at(id);
      if(net.dumped) return;
      std::array<Time,3> expected{};
      // Integrate clipped, nonoverlapping intervals directly, independently
      // of the production SAIF printer's previous/current event walk.
      auto &h=*net.history;
      for(size_t k=0;k<h.size();++k) {
        Time left=std::max(on,h[k].time);
        Time right=std::min(off,k+1<h.size()?h[k+1].time:off);
        if(right>left) expected[h[k].value<2?h[k].value:2]+=right-left;
      }
      if(actual.at(net.name)!=expected) throw std::runtime_error("Residence mismatch: "+net.name);
      actual.erase(net.name); net.dumped=true; ++checked;
    };
    for(size_t block=0;block<blocks;++block) {
      size_t n,id;
      input>>n; for(size_t i=0;i<n;++i) input>>id; // batch cache eviction
      input>>n; std::vector<size_t> deleted;
      for(size_t i=0;i<n;++i) { input>>id; check(id-4); deleted.push_back(id-4); }
      for(auto id:deleted) History().swap(*nets[id].history);
      input>>n; for(size_t i=0;i<n;++i) input>>id; // batch cache insertion
      std::vector<std::pair<size_t,History>> outputs;
      for(size_t slot=0;slot<10000;++slot) {
        GateSpec g; input>>g.function;
        if(!input) throw std::runtime_error("Truncated netlist block");
        if(g.function>=nf) continue;
        const auto &f=functions[g.function];
        g.inputs.resize(f.inputs); g.delays.resize(12*f.inputs);
        for(auto &id:g.inputs) { input>>id; id-=4; }
        input>>g.output; g.output-=4;
        for(auto &d:g.delays) input>>d;
        auto result=evaluate(g,f,histories,off);
        if(block<startCPU) { outputs.emplace_back(g.output,std::move(result)); ++batchGates; }
        else { *histories.at(g.output)=std::move(result); ++cpuGates; }
        ++gates;
      }
      for(auto &out:outputs) *histories.at(out.first)=std::move(out.second);
    }
    for(size_t id=0;id<nets.size();++id) check(id);
    if(!actual.empty()) throw std::runtime_error("Unexpected SAIF nets");
    std::cout<<"PASS exact independent residence times: "<<checked<<" nets, "<<gates
             <<" gates ("<<batchGates<<" batch, "<<cpuGates<<" CPU)\n";
  } catch(const std::exception &e) { std::cerr<<"FAIL "<<e.what()<<'\n'; return 1; }
}
