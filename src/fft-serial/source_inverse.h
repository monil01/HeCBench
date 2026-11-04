// Validation-only source CPU inverse, not a production FFT replacement.
// Derived from the original fft-cuda/reference.h phase ordering at SIZE=64.
// Only direction/IFFT butterflies and the original final divide512 differ.
// Original UT-Battelle license is retained in LICENSE.
static void ifft1D_512_source_reference (T2* work, const int n_ffts)
{
  const int reversed[] = {0,4,2,6,1,5,3,7};
  for (int n = 0; n < n_ffts; n++) {
    T smem[9*64];
    T2 buffer[8*64];
    T2 *data;
    int i, j, gid, tid, hi, lo;
    for (tid = 0; tid < 64; tid++) {
      gid = n * 512 + tid;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) data[i] = work[gid+i*64];

      IFFT8( data );

      for(j = 1; j < 8; j++ ) {
        data[j] = cmplx_mul( data[j],root_of_unity(reversed[j]*tid,512) );
      }
    }

    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) smem[hi*8+lo+i*66] = data[reversed[i]].x;
    }

    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) data[i].x = smem[lo*66+hi+i*8];
    }

    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) smem[hi*8+lo+i*66] = data[reversed[i]].y;
    }

    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) data[i].y= smem[lo*66+hi+i*8];
    }

    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      data = buffer + tid * 8;
      IFFT8( data );
      for(j = 1; j < 8; j++ ) {
        data[j] = cmplx_mul( data[j],root_of_unity(reversed[j]*hi,64) );
      }
    }

    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) smem[hi*8+lo+i*72] = data[reversed[i]].x;
    }
    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) data[i].x = smem[hi*72+lo+i*8];
    }
    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) smem[hi*8+lo+i*72] = data[reversed[i]].y;
    }
    for (tid = 0; tid < 64; tid++) {
      hi = tid>>3;
      lo = tid&7;
      data = buffer + tid * 8;
      for(i = 0; i < 8; i++ ) data[i].y= smem[hi*72+lo+i*8];
    }

    for (tid = 0; tid < 64; tid++) {
      data = buffer + tid * 8;
      IFFT8( data );
      for(i = 0; i < 8; i++ ) {
        data[i].x = data[i].x/(T)512;
        data[i].y = data[i].y/(T)512;
      }
      for(i = 0; i < 8; i++ ) {
        gid = n * 512 + tid;
        work[gid+i*64] = data[reversed[i]];
      }
    }
  }
}
