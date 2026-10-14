/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */
 

#define NUM_THREADS   64      // Number of threads per work group.



inline float clamp(float x, float upper, float lower)
{
    return fminf(upper, fmaxf(x, lower));
}

inline void operator+=(float4 &a, float4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}

inline float4 operator+(float4 a, float4 b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w};
}

inline float4 operator*(float4 a, float4 b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w};
}

inline float4 operator-(float4 a, float4 b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w};
}

inline float4 operator*(float4 a, float b)
{
    return {a.x * b, a.y * b, a.z * b,  a.w * b};
}

inline float4 operator*(float b, float4 a)
{
    return {b * a.x, b * a.y, b * a.z, b * a.w};
}

float4 firstEigenVector( float* matrix )
{
    // 8 iterations seems to be more than enough.

    float4 v = {1.0f, 1.0f, 1.0f, 0.0f};
    for(int i = 0; i < 8; i++) {
      float x = v.x * matrix[0] + v.y * matrix[1] + v.z * matrix[2];
      float y = v.x * matrix[1] + v.y * matrix[3] + v.z * matrix[4];
      float z = v.x * matrix[2] + v.y * matrix[4] + v.z * matrix[5];
      float m = fmaxf(fmaxf(x, y), z);        
      float iv = 1.0f / m;
      
      v.x = x * iv;
      v.y = y * iv;
      v.z = z * iv;      
    }

    return v;
}


// All logical color lanes are loaded before warp-assumed source operations.
// Explicit previous/next arrays give each source stage simultaneous semantics.
void loadColorBlock(const uint* image,float4* colors,float4* sums,int* xrefs,float* covariance,int bid) {
  float4 original[16],next[16];
  for (int idx=0;idx<16;++idx) {
    uint c=image[bid*16+idx];
    original[idx]={((c>>0)&255)*(1.f/255.f),((c>>8)&255)*(1.f/255.f),
                   ((c>>16)&255)*(1.f/255.f),0.f};
    sums[idx]=original[idx];
  }
  for (int bit=8;bit;bit>>=1) {
    for (int idx=0;idx<16;++idx) next[idx]=sums[idx]+sums[idx^bit];
    for (int idx=0;idx<16;++idx) sums[idx]=next[idx];
  }
  for (int idx=0;idx<16;++idx) {
    float4 diff=original[idx]-sums[idx]*float4{.0625f,.0625f,.0625f,.0625f};
    covariance[6*idx+0]=diff.x*diff.x;
    covariance[6*idx+1]=diff.x*diff.y;
    covariance[6*idx+2]=diff.x*diff.z;
    covariance[6*idx+3]=diff.y*diff.y;
    covariance[6*idx+4]=diff.y*diff.z;
    covariance[6*idx+5]=diff.z*diff.z;
  }
  for (int d=8;d;d>>=1)
    for (int idx=0;idx<d;++idx)
      for (int k=0;k<6;++k) covariance[6*idx+k]+=covariance[6*(idx+d)+k];
  float values[16];
  // Source computes the same8-iteration axis in each active color lane.
  for (int idx=0;idx<16;++idx) {
    float4 axis=firstEigenVector(covariance);
    values[idx]=original[idx].x*axis.x+original[idx].y*axis.y+original[idx].z*axis.z;
    xrefs[idx]=0;
  }
  for (int idx=0;idx<16;++idx)
    for (int i=0;i<16;++i) xrefs[idx]+=(values[i]<values[idx]);
  for (int i=0;i<15;++i)
    for (int idx=i+1;idx<16;++idx) if (xrefs[idx]==xrefs[i]) ++xrefs[idx];
  // Capture ALL original values before the source scattered rank writes.
  for (int idx=0;idx<16;++idx) colors[xrefs[idx]]=original[idx];
}

// ////////////////////////////////////////////////////////////////////////////////
// // Round color to RGB565 and expand
// ////////////////////////////////////////////////////////////////////////////////
float4 roundAndExpand(float4 v, ushort * w)
{
    ushort x = rint(clamp(v.x, 1.0f, 0.0f) * 31.0f);
    ushort y = rint(clamp(v.y, 1.0f, 0.0f) * 63.0f);
    ushort z = rint(clamp(v.z, 1.0f, 0.0f) * 31.0f);

    *w = ((x << 11) | (y << 5) | z);
    v.x = x * 0.03227752766457f; // approximate integer bit expansion.
    v.y = y * 0.01583151765563f;
    v.z = z * 0.03227752766457f;
    return v;
}

////////////////////////////////////////////////////////////////////////////////
// Evaluate permutations
////////////////////////////////////////////////////////////////////////////////
float evalPermutation( const float4* colors, uint permutation, ushort* start, ushort* end, float4 color_sum,
                       const float* alphaTable4, const int* prods4, float weight)
{
    float4 alphax_sum = {0.0f, 0.0f, 0.0f, 0.0f};
    int akku = 0;

    // Compute alpha & beta for this permutation.
    for (int i = 0; i < 16; i++)
    {
        const uint bits = permutation >> (2*i);

        alphax_sum += alphaTable4[bits & 3] * colors[i];
        akku += prods4[bits & 3];
    }

    float alpha2_sum = (akku >> 16);
    float beta2_sum = ((akku >> 8) & 0xff);
    float alphabeta_sum = ((akku >> 0) & 0xff);
    float4 betax_sum = weight * color_sum - alphax_sum;

    //// Compute endpoints using least squares.
 
    // alpha2, beta2, alphabeta and factor could be precomputed for each permutation, but it's faster to recompute them.
    const float factor = 1.0f / (alpha2_sum * beta2_sum - alphabeta_sum * alphabeta_sum);

    float4 a = (alphax_sum * beta2_sum - betax_sum * alphabeta_sum) * factor;
    float4 b = (betax_sum * alpha2_sum - alphax_sum * alphabeta_sum) * factor;
    
    // Round a, b to the closest 5-6-5 color and expand...
    a = roundAndExpand(a, start);
    b = roundAndExpand(b, end);

    // compute the error
    float4 e = a * a * alpha2_sum + b * b * beta2_sum + 2.0f * (a * b * alphabeta_sum - a * alphax_sum - b * betax_sum);

    return (1.0f/weight) * (e.x + e.y + e.z);
}

float evalPermutation3(const float4 * colors, uint permutation, ushort * start, ushort * end, float4 color_sum,
                       float* alphaTable3, int* prods3)
{
    float4 alphax_sum = {0.0f, 0.0f, 0.0f, 0.0f};
    int akku = 0;

    // Compute alpha & beta for this permutation.
    for (int i = 0; i < 16; i++)
    {
        const uint bits = permutation >> (2*i);

        alphax_sum += alphaTable3[bits & 3] * colors[i];
        akku += prods3[bits & 3];
    }

    float alpha2_sum = (akku >> 16);
    float beta2_sum = ((akku >> 8) & 0xff);
    float alphabeta_sum = ((akku >> 0) & 0xff);
    float4 betax_sum = 4.0f * color_sum - alphax_sum;

    const float factor = 1.0f / (alpha2_sum * beta2_sum - alphabeta_sum * alphabeta_sum);

    float4 a = (alphax_sum * beta2_sum - betax_sum * alphabeta_sum) * factor;
    float4 b = (betax_sum * alpha2_sum - alphax_sum * alphabeta_sum) * factor;
    
    // Round a, b to the closest 5-6-5 color and expand...
    a = roundAndExpand(a, start);
    b = roundAndExpand(b, end);

    // compute the error
    float4 e = a * a * alpha2_sum + b * b * beta2_sum + 2.0f * (a * b * alphabeta_sum - a * alphax_sum - b * betax_sum);

    return (0.25f) * (e.x + e.y + e.z);
}

uint4 evalAllPermutations(const float4 * colors,  const unsigned int * permutations,			 
			  float *errors, float4 color_sum,  uint * s_permutations, 
                          const float* alphaTable4, const int* prods4,
                          const float* alphaTable3, const int* prods3, int idx)
{

    uint bestStart=0;
    uint bestEnd=0;
    uint bestPermutation=0;
    uint temp;

  
    float bestError = FLT_MAX;
    
    for(int i = 0; i < 16; i++)
    {
      int pidx = idx + NUM_THREADS * i;
        if (pidx >= 992) break;
        
        ushort start, end;
        uint permutation = permutations[pidx];
        if (pidx < 160) s_permutations[pidx] = permutation;
                
        float error = evalPermutation(colors, permutation, &start, &end, color_sum, alphaTable4, prods4, 9.0f);        
        if (error < bestError)
        {
            bestError = error;
            bestPermutation = permutation;
            bestStart = start;
            bestEnd = end;
        }
    }

    if (bestStart < bestEnd)
    {
        temp = bestEnd;
        bestEnd = bestStart;
        bestStart = temp;
        
        bestPermutation ^= 0x55555555;    // Flip indices.
    }

    for(int i = 0; i < 3; i++)
    {
        int pidx = idx + NUM_THREADS * i;
        if (pidx >= 160) break;
        
        ushort start, end;
        uint permutation = s_permutations[pidx];
        float error = evalPermutation(colors, permutation, &start, &end, color_sum, alphaTable3, prods3, 4.0f);
        if (error < bestError)
        {
            bestError = error;
            bestPermutation = permutation;
            bestStart = start;
            bestEnd = end;
            
            if (bestStart > bestEnd)
            {
                temp = bestEnd;
                bestEnd = bestStart;
                bestStart = temp;

                bestPermutation ^= (~bestPermutation >> 1) & 0x55555555;    // Flip indices.
            }
        }
    }

    errors[idx] = bestError;
    
    uint4 result = {bestStart, bestEnd, bestPermutation, 0};
    return result;
}

////////////////////////////////////////////////////////////////////////////////
// Find index with minimum error
////////////////////////////////////////////////////////////////////////////////
int findMinError(float* errors,int* indices) {
  for (int idx=0;idx<NUM_THREADS;++idx) indices[idx]=idx;
  for (int d=NUM_THREADS/2;d;d>>=1) {
    float nextError[NUM_THREADS];
    int nextIndex[NUM_THREADS];
    for (int idx=0;idx<NUM_THREADS;++idx) {
      float err0=errors[idx];
      float err1=idx+d<NUM_THREADS ? errors[idx+d] : FLT_MAX;
      int index1=idx+d<NUM_THREADS ? indices[idx+d] : 0;
      nextError[idx]=err1<err0 ? err1 : err0;
      nextIndex[idx]=err1<err0 ? index1 : indices[idx];
    }
    for (int idx=0;idx<NUM_THREADS;++idx) {
      errors[idx]=nextError[idx];indices[idx]=nextIndex[idx];
    }
  }
  return indices[0];
}

//Save DXT block
void saveBlockDXT1(uint start, uint end, uint permutation,  int* xrefs,  uint* result, int bid)
{

    if (start == end)
    {
        permutation = 0;
    }
    
    // Reorder permutation.
    uint indices = 0;
    for(int i = 0; i < 16; i++)
    {
        int ref = xrefs[i];
        indices |= ((permutation >> (2 * ref)) & 3) << (2 * i);
    }
    
    // Write endpoints.
    //result[bid].x = (end << 16) | start;
    
    // Write palette indices.
    //result[bid].y = indices;
    result[2*bid] = (end << 16) | start;
    result[2*bid+1] = indices;
}


static void compressBlock(const uint* image,const uint* permutations,uint* output,int bid) {
  const float alpha4[4]={9.f,0.f,6.f,3.f},alpha3[4]={4.f,0.f,2.f,2.f};
  const int prods4[4]={0x090000,0x000900,0x040102,0x010402};
  const int prods3[4]={0x040000,0x000400,0x040101,0x010401};
  float4 colors[16],sums[16];
  float covariance[96],errors[64];
  int xrefs[16],indices[64];
  uint shared_permutations[160];
  uint4 best[64];
  loadColorBlock(image,colors,sums,xrefs,covariance,bid);
  // Every lane consumes only its own strided shared-permutation entries.
  // All four-color evaluations complete per lane before its three-color body.
  for (int idx=0;idx<64;++idx)
    best[idx]=evalAllPermutations(colors,permutations,errors,sums[0],shared_permutations,
                                 alpha4,prods4,alpha3,prods3,idx);
  int winner=findMinError(errors,indices);
  saveBlockDXT1(best[winner].x,best[winner].y,best[winner].z,xrefs,output,bid);
}

