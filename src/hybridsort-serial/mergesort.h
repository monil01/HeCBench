#ifndef __MERGESORT
#define __MERGESORT

#include "bucketsort.h"
float4 sortElem(float4);
float4 getLowest(float4, float4);
float4 getHighest(float4, float4);
float4 loadVector(const float4*, int);
void storeVector(float4*, int, float4);
void mergeSortPass(const float4*, float4*, const int*, int, int, int, int, int, int);
void mergePack(float4*, const float4*, const int*, const int*, const unsigned*, int, int);

float4* runMergeSort(int listsize, int divisions,
					 float4 *d_origList, float4 *d_resultList,
					 int *sizes, int *nullElements,
					 unsigned int *origOffsets);
#endif
