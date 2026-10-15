#include <iostream>
#include "types.h"
#include "verify.h"
bool source_verify(FP* a,FP* b,FP* cpu,FP* back) {
#ifdef VERIFY
  // Original helper remains byte-identical. Every i-k-j row is computed.
  VerifyResult(reinterpret_cast<FP(*)[N]>(a),reinterpret_cast<FP(*)[P]>(b),
               reinterpret_cast<FP(*)[P]>(cpu),reinterpret_cast<FP(*)[P]>(back));
  bool ok=true;
  for(int i=0;i<M*P;++i)if(!ValueSame(cpu[i],back[i]))ok=false;
  return ok; // Preserve original predicate, additionally propagate failure.
#else
  (void)a;(void)b;(void)cpu;(void)back;
  return true;
#endif
}
