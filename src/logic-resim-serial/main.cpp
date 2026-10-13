#include "vcdParser.h"
#include "interParser.h"
#include "FileReader.h"
#include "SAIF.h"
#include <stdexcept>
#include <string>
int main(int argc, char **argv) {
  if (argc != 6) {
    std::cerr << "Usage: " << argv[0] << " intermediate input.vcd dumpon dumpoff result.saif\n";
    return 1;
  }
  try {
    tUnit on = std::stoull(argv[3]), off = std::stoull(argv[4]);
    if (on > off) throw std::runtime_error("Invalid dump range");
    std::string output(argv[5]);
    FileReader vcd(argv[2]), intermediate(argv[1]);
    Simulator simulator(off);
    interParser parser(&simulator);
    char *blocks = parser.parseHeader(intermediate.getPtr());
    vcdParser waveform(parser.getWireMgr(), off);
    waveform.parseAll(vcd.getPtr());
    SAIFprinter printer(on, off, output, waveform.getSAFIHeader(),
                        parser.getTransC(), waveform.getModCounter());
    parser.parseInst(blocks, &printer);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
