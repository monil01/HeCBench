#pragma once
#include <cstdint>
#include <cstddef>
struct SerialWork {
  uint64_t lanes=0,pixels=0,clears=0,publishes=0,reductions=0;
};
void serial_input(const void*,size_t,int,int,int,int,int,const unsigned int*);
void serial_observe(const unsigned int*,const unsigned int*,int,int,int,int,int,int,bool,const SerialWork&);
void serial_close();
