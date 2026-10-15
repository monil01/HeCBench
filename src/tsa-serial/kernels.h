template<typename T, int BLOCK_WIDTH, int BLOCK_HEIGHT, int MARGIN_X, int MARGIN_Y, int BACKWARDS>
inline void trotter_vert_pair(
    T a, T b,
    int width, int height,
    T &cell_r, T &cell_i,
    int kx, int ky, int py,
    T rl[BLOCK_HEIGHT][BLOCK_WIDTH],
    T im[BLOCK_HEIGHT][BLOCK_WIDTH])
{
  T peer_r;
  T peer_i;

  const int ky_peer = ky + 1 - 2 * BACKWARDS;
  if (py >= BACKWARDS && py < height - 1 + BACKWARDS && ky >= BACKWARDS && ky < BLOCK_HEIGHT - 1 + BACKWARDS) {
    peer_r = rl[ky_peer][kx];
    peer_i = im[ky_peer][kx];
    rl[ky_peer][kx] = a * peer_r - b * cell_i;
    im[ky_peer][kx] = a * peer_i + b * cell_r;
    cell_r = a * cell_r - b * peer_i;
    cell_i = a * cell_i + b * peer_r;
  }
}


template<typename T, int BLOCK_WIDTH, int BLOCK_HEIGHT, int MARGIN_X, int MARGIN_Y, int BACKWARDS>
inline void trotter_horz_pair(
    T a, T b,
    int width, int height,
    T &cell_r, T &cell_i,
    int kx, int ky, int px,
    T rl[BLOCK_HEIGHT][BLOCK_WIDTH],
    T im[BLOCK_HEIGHT][BLOCK_WIDTH])
{
  T peer_r;
  T peer_i;

  const int kx_peer = kx + 1 - 2 * BACKWARDS;
  if (px >= BACKWARDS && px < width - 1 + BACKWARDS && kx >= BACKWARDS && kx < BLOCK_WIDTH - 1 + BACKWARDS) {
    peer_r = rl[ky][kx_peer];
    peer_i = im[ky][kx_peer];
    rl[ky][kx_peer] = a * peer_r - b * cell_i;
    im[ky][kx_peer] = a * peer_i + b * cell_r;
    cell_r = a * cell_r - b * peer_i;
    cell_i = a * cell_i + b * peer_r;
  }
}


// Existing source kernel template, with each publication barrier lowered into
// complete logical-lane phases. No private lane state is shared across lanes.
template<typename T, int STEPS, int BLOCK_X, int BLOCK_Y, int MARGIN_X, int MARGIN_Y, int STRIDE_Y>
void kernel(
    int teamX, int teamY,
    T a, T b, int width, int height,
    const T * __restrict p_real,
    const T * __restrict p_imag,
          T * __restrict p2_real,
          T * __restrict p2_imag)
{
  const int teams = teamX * teamY;
  const int threads = BLOCK_X * STRIDE_Y;
  const int parts = BLOCK_Y / (STRIDE_Y * 2);
  for (int team = 0; team < teams; ++team) {
    // Source leaves out-of-domain slots undefined. Zero only makes those
    // discarded halo values deterministic; physical pair guards are unchanged.
    T rl[BLOCK_Y][BLOCK_X] = {};
    T im[BLOCK_Y][BLOCK_X] = {};
    T register_r[threads][parts];
    T register_i[threads][parts];
    for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;

      if (px >= 0 && px < width) {
        for (int i=0, pidx=py*width+px; i<BLOCK_Y/STRIDE_Y; ++i, pidx+=STRIDE_Y*width)
          if (py+i*STRIDE_Y >= 0 && py+i*STRIDE_Y < height) {
            rl[threadIdx_y+i*STRIDE_Y][threadIdx_x] = p_real[pidx];
            im[threadIdx_y+i*STRIDE_Y][threadIdx_x] = p_imag[pidx];
          }
      }
    } // original load barrier
    for (int lane=0; lane<threads; ++lane) {
      int threadIdx_x=lane%BLOCK_X, threadIdx_y=lane/BLOCK_X;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

      for (int part=0; part<parts; ++part) {
        register_r[lane][part] = rl[sy+part*2*STRIDE_Y][sx];
        register_i[lane][part] = im[sy+part*2*STRIDE_Y][sx];
      }
    }
    for (int step=0; step<STEPS; ++step) {
      // Source phase 1: vert, BACKWARDS=0.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;
        (void)px;
        T *cell_r=register_r[lane], *cell_i=register_i[lane];
        int checkerboard_py=blockIdx_y*(BLOCK_Y-2*STEPS*MARGIN_Y)+sy-STEPS*MARGIN_Y;
        for (int part=0; part<parts; ++part)
          trotter_vert_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,0>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,checkerboard_py+part*2*STRIDE_Y,rl,im);
      } // original pair publication barrier
      // Source phase 2: horz, BACKWARDS=0.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;

        T *cell_r=register_r[lane], *cell_i=register_i[lane];

        for (int part=0; part<parts; ++part)
          trotter_horz_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,0>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,px,rl,im);
      } // original pair publication barrier
      // Source phase 3: vert, BACKWARDS=1.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;
        (void)px;
        T *cell_r=register_r[lane], *cell_i=register_i[lane];
        int checkerboard_py=blockIdx_y*(BLOCK_Y-2*STEPS*MARGIN_Y)+sy-STEPS*MARGIN_Y;
        for (int part=0; part<parts; ++part)
          trotter_vert_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,1>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,checkerboard_py+part*2*STRIDE_Y,rl,im);
      } // original pair publication barrier
      // Source phase 4: horz, BACKWARDS=1.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;

        T *cell_r=register_r[lane], *cell_i=register_i[lane];

        for (int part=0; part<parts; ++part)
          trotter_horz_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,1>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,px,rl,im);
      } // original pair publication barrier
      // Source phase 5: horz, BACKWARDS=1.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;

        T *cell_r=register_r[lane], *cell_i=register_i[lane];

        for (int part=0; part<parts; ++part)
          trotter_horz_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,1>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,px,rl,im);
      } // original pair publication barrier
      // Source phase 6: vert, BACKWARDS=1.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;
        (void)px;
        T *cell_r=register_r[lane], *cell_i=register_i[lane];
        int checkerboard_py=blockIdx_y*(BLOCK_Y-2*STEPS*MARGIN_Y)+sy-STEPS*MARGIN_Y;
        for (int part=0; part<parts; ++part)
          trotter_vert_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,1>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,checkerboard_py+part*2*STRIDE_Y,rl,im);
      } // original pair publication barrier
      // Source phase 7: horz, BACKWARDS=0.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;

        T *cell_r=register_r[lane], *cell_i=register_i[lane];

        for (int part=0; part<parts; ++part)
          trotter_horz_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,0>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,px,rl,im);
      } // original pair publication barrier
      // Source phase 8: vert, BACKWARDS=0.
      for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

        (void)py;
        (void)px;
        T *cell_r=register_r[lane], *cell_i=register_i[lane];
        int checkerboard_py=blockIdx_y*(BLOCK_Y-2*STEPS*MARGIN_Y)+sy-STEPS*MARGIN_Y;
        for (int part=0; part<parts; ++part)
          trotter_vert_pair<T,BLOCK_X,BLOCK_Y,STEPS*MARGIN_X,STEPS*MARGIN_Y,0>(
              a,b,width,height,cell_r[part],cell_i[part],
              sx,sy+part*2*STRIDE_Y,checkerboard_py+part*2*STRIDE_Y,rl,im);
      } // original pair publication barrier
    }
    for (int lane=0; lane<threads; ++lane) {
      int threadIdx_x=lane%BLOCK_X, threadIdx_y=lane/BLOCK_X;
      int sx = threadIdx_x;
      int sy = 2 * threadIdx_y +
          (((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) ?
            threadIdx_x % 2 : 1 - threadIdx_x % 2);

      for (int part=0; part<parts; ++part) {
        rl[sy+part*2*STRIDE_Y][sx] = register_r[lane][part];
        im[sy+part*2*STRIDE_Y][sx] = register_i[lane][part];
      }
    } // original register-store barrier
    for (int lane=0; lane<threads; ++lane) {
      int blockIdx_x = team % teamX;
      int blockIdx_y = team / teamX;
      int threadIdx_x = lane % BLOCK_X;
      int threadIdx_y = lane / BLOCK_X;
      int px = blockIdx_x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx_x - STEPS * MARGIN_X;
      int py = blockIdx_y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx_y - STEPS * MARGIN_Y;

      int sx=threadIdx_x+STEPS*MARGIN_X;
      int sy=threadIdx_y+STEPS*MARGIN_Y;
      px+=STEPS*MARGIN_X;
      py+=STEPS*MARGIN_Y;
      if (sx<BLOCK_X-STEPS*MARGIN_X && px<width)
        for (int i=0,pidx=py*width+px; i<BLOCK_Y/STRIDE_Y; ++i,pidx+=STRIDE_Y*width)
          if (sy+i*STRIDE_Y<BLOCK_Y-STEPS*MARGIN_Y && py+i*STRIDE_Y<height) {
            p2_real[pidx] = rl[sy+i*STRIDE_Y][sx];
            p2_imag[pidx] = im[sy+i*STRIDE_Y][sx];
          }
    }
  }
}
