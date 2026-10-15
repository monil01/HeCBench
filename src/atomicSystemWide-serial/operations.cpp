/* Copyright 1993-2016 NVIDIA Corporation. All rights reserved.
 * Upstream source notice refers to the associated NVIDIA EULA; see NOTICE. */
#include "kernels.h"
#include <cstring>
std::int32_t signed_word(Word value){
  const std::int64_t decoded=value<=INT32_MAX?std::int64_t(value):std::int64_t(value)-INT64_C(4294967296);
  return static_cast<std::int32_t>(decoded);
}
Word projected_shift(Word tid){return tid<32?(Word(1)<<tid):Word(0);}
Word plain_cas(Word&value,Word expected,Word desired){Word old=value;if(old==expected)value=desired;return old;}
void initial_state(Word state[10]){for(unsigned i=0;i<10;++i)state[i]=0;state[7]=state[9]=0xff;}
static void begin(StepEvent&event,const Word state[10],Word tid,Word inner,bool cpu){
  std::memcpy(event.before,state,40);event.tid=tid;event.inner=inner;event.cpu=cpu?1:0;
}
static void finish(StepEvent&event,const Word state[10]){std::memcpy(event.after,state,40);observe_step(event);}
void gpu_step(Word state[10],Word tid,Word inner){
  StepEvent event{};begin(event,state,tid,inner,false);
  state[0]+=Word(10);
  event.exchange_old=state[1];state[1]=tid;
  if(signed_word(state[2])<signed_word(tid))state[2]=tid;
  if(signed_word(state[3])>signed_word(tid))state[3]=tid;
  // Source increment/decrement slots4/5 are disabled: never update them.
  event.cas_expected=tid-Word(1);event.cas_desired=tid;
  event.cas_old=plain_cas(state[6],event.cas_expected,event.cas_desired);
  event.cas_success=event.cas_old==event.cas_expected;
  state[7]&=Word(2)*tid+Word(7);
  state[8]|=projected_shift(tid);
  state[9]^=tid;
  finish(event,state);
}
Attempts cpu_step(Word state[10],Word tid,Word inner){
  StepEvent event{};begin(event,state,tid,inner,true);
  state[0]+=Word(10);
  event.exchange_old=state[1];state[1]=tid;
  // Literal source load/CAS/returned-old retry stages. In the selected
  // no-interference serial order every actual do-loop has one attempt.
  do {
    event.max_expected=state[2];
    event.max_desired=signed_word(event.max_expected)<signed_word(tid)?tid:event.max_expected;
    event.max_old=plain_cas(state[2],event.max_expected,event.max_desired);
    ++event.max_attempts;
  }while(event.max_old!=event.max_expected);
  do {
    event.min_expected=state[3];
    event.min_desired=signed_word(event.min_expected)>signed_word(tid)?tid:event.min_expected;
    event.min_old=plain_cas(state[3],event.min_expected,event.min_desired);
    ++event.min_attempts;
  }while(event.min_old!=event.min_expected);
  event.cas_expected=tid-Word(1);event.cas_desired=tid;
  event.cas_old=plain_cas(state[6],event.cas_expected,event.cas_desired);
  event.cas_success=event.cas_old==event.cas_expected;
  state[7]&=Word(2)*tid+Word(7);
  // P1: explicitly selected CPU projection, not x86 masked-shift semantics.
  state[8]|=projected_shift(tid);
  state[9]^=tid;
  finish(event,state);
  return {event.max_attempts,event.min_attempts};
}
