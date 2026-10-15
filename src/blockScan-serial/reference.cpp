// Original Initialize, unchanged arithmetic/order. Notice: LICENSE.
#include "block.hpp"
int Initialize(int*h_in,int*h_reference,int num_items){
 int inclusive=0;
 for(int i=0;i<num_items;++i){h_in[i]=i%17;h_reference[i]=inclusive;inclusive+=h_in[i];}
 return inclusive;
}
