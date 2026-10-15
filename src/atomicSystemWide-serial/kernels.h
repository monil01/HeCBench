/* Copyright 1993-2016 NVIDIA Corporation. All rights reserved.
 * Upstream source notice refers to the associated NVIDIA EULA; see NOTICE. */
#pragma once
#include <cstdint>
#include <limits>
using Word=std::uint32_t;
static_assert(std::numeric_limits<Word>::digits==32&&sizeof(Word)==4,"32-bit source words");
static_assert(sizeof(int)==4&&std::numeric_limits<int>::digits==31,"32-bit source loop indexes");
constexpr unsigned threads_per_block=256,number_of_blocks=64,words_count=10;
struct Counters {std::uint64_t visits=0,max_attempts=0,min_attempts=0;};
struct StepEvent {
  Word before[10],after[10];
  Word tid,inner,cpu,exchange_old,cas_old,cas_expected,cas_desired,cas_success;
  Word max_expected,max_old,max_desired,max_attempts;
  Word min_expected,min_old,min_desired,min_attempts;
};
static_assert(sizeof(StepEvent)==36*4,"No event padding");
struct Attempts {Word max,min;};
std::int32_t signed_word(Word);
Word projected_shift(Word tid);
Word plain_cas(Word&,Word expected,Word desired);
void initial_state(Word state[10]);
void gpu_step(Word state[10],Word tid,Word inner);
Attempts cpu_step(Word state[10],Word tid,Word inner);
void gpu_phase(Word state[10],unsigned blocks,unsigned threads,int loops,Counters&);
void cpu_phase(Word state[10],unsigned lanes,int loops,Counters&);
void observe_step(const StepEvent&);
bool verify(const Word state[10],int len,int loops);
bool state_io(const Word initial[10],const Word gpu[10],const Word final[10],int loops,const Counters&,const Counters&);
