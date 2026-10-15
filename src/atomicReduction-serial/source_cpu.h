#ifndef ATOMIC_REDUCTION_SERIAL_SOURCE_CPU_H
#define ATOMIC_REDUCTION_SERIAL_SOURCE_CPU_H
inline int source1(const int* array,int arrayLength){int sum=0;for (int i = 0; i < arrayLength; i++) {
          sum += array[i];
        }return sum;}
inline int source2(const int* array,int arrayLength){int sum=0;for (int i = 0; i < arrayLength/2; i++) { 
          sum += array[i*2] + array[i*2+1];
        }return sum;}
inline int source4(const int* array,int arrayLength){int sum=0;for (int i = 0; i < arrayLength/4; i++) { 
          sum += array[i*4] + array[i*4+1] + array[i*4+2] + array[i*4+3];
        }return sum;}
inline int source8(const int* array,int arrayLength){int sum=0;for (int i = 0; i < arrayLength/8; i++) { 
          sum += array[i*8] + array[i*8+1] + array[i*8+2] + array[i*8+3] + 
                 array[i*8+4] + array[i*8+5] + array[i*8+6] + array[i*8+7];
        }return sum;}
inline int source16(const int* array,int arrayLength){int sum=0;for (int i = 0; i < arrayLength/16; i++) { 
          sum += array[i*16] + array[i*16+1] + array[i*16+2] + array[i*16+3] + 
                 array[i*16+4] + array[i*16+5] + array[i*16+6] + array[i*16+7] +
                 array[i*16+8] + array[i*16+9] + array[i*16+10] + array[i*16+11] +
                 array[i*16+12] + array[i*16+13] + array[i*16+14] + array[i*16+15];
        }return sum;}
#endif
