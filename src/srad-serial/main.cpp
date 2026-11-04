#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>

#include "./main.h"
#include "./util/graphics/graphics.h"
#include "./util/graphics/resize.h"

// Preserve the source's 256-lane reduction order, including partial blocks.
// Every level addresses its inputs with the level's stride (mul).
static void reduce_statistics(fp* sums, fp* sums2, long count) {
  long stride = 1;
  while (count > 1) {
    const long blocks = (count + NUMBER_THREADS - 1) / NUMBER_THREADS;
    for (long block = 0; block < blocks; ++block) {
      const long start = block * NUMBER_THREADS;
      const int valid = (int)((count - start < NUMBER_THREADS)
                             ? count - start : NUMBER_THREADS);
      fp a[NUMBER_THREADS], b[NUMBER_THREADS];
      for (int lane = 0; lane < valid; ++lane) {
        a[lane] = sums[(start + lane) * stride];
        b[lane] = sums2[(start + lane) * stride];
      }
      int prefix = 1;
      while (prefix * 2 <= valid) prefix *= 2;
      for (int width = 2; width <= prefix; width *= 2)
        for (int lane = width - 1; lane < prefix; lane += width) {
          a[lane] += a[lane - width / 2];
          b[lane] += b[lane - width / 2];
        }
      for (int lane = prefix; lane < valid; ++lane) {
        a[prefix - 1] += a[lane];
        b[prefix - 1] += b[lane];
      }
      sums[start * stride] = a[prefix - 1];
      sums2[start * stride] = b[prefix - 1];
    }
    count = blocks;
    stride *= NUMBER_THREADS;
  }
}

int main(int argc, char* argv []) {

  // times
  std::chrono::steady_clock::time_point time[13];

  time[0] = std::chrono::steady_clock::now();

  // inputs image, input paramenters
  fp* image_ori;                      // originalinput image
  int image_ori_rows;
  int image_ori_cols;
  long image_ori_elem;

  // inputs image, input paramenters
  fp* image;                          // input image
  int Nr,Nc;                          // IMAGE nbr of rows/cols/elements
  long Ne;

  // algorithm parameters
  int niter;                          // nbr of iterations
  fp lambda;                          // update step size

  // size of IMAGE
  int r1,r2,c1,c2;                    // row/col coordinates of uniform ROI
  long NeROI;                         // ROI nbr of elements

  // surrounding pixel indicies
  int* iN, *iS, *jE, *jW;

  // counters
  int iter;   // primary loop
  long i,j;     // image row/col

  // memory sizes
  int mem_size_i;
  int mem_size_j;

  fp meanROI;
  fp meanROI2;
  fp varROI;
  fp q0sqr;

  time[1] = std::chrono::steady_clock::now();

  if(argc != 5){
    printf("Usage: %s <repeat> <lambda> <number of rows> <number of columns>\n", argv[0]);
    return 1;
  }
  else{
    niter = atoi(argv[1]);
    lambda = atof(argv[2]);
    Nr = atoi(argv[3]);
    Nc = atoi(argv[4]);
  }

  time[2] = std::chrono::steady_clock::now();

  //================================================================================80
  //   READ IMAGE (SIZE OF IMAGE HAS TO BE KNOWN)
  //================================================================================80

  image_ori_rows = 502;
  image_ori_cols = 458;
  image_ori_elem = image_ori_rows * image_ori_cols;
  image_ori = (fp*)malloc(sizeof(fp) * image_ori_elem);

  const char* input_image_path = "../data/srad/image.pgm";
  if ( !read_graphics( input_image_path, image_ori, image_ori_rows, image_ori_cols, 1) ) {
    printf("ERROR: failed to read input image at %s\n", input_image_path);
    if (image_ori != NULL) free(image_ori);
    return -1; // exit on file i/o error 
  }

  time[3] = std::chrono::steady_clock::now();

  //================================================================================80
  //   RESIZE IMAGE (ASSUMING COLUMN MAJOR STORAGE OF image_orig)
  //================================================================================80

  Ne = Nr*Nc;

  image = (fp*)malloc(sizeof(fp) * Ne);

  resize(image_ori, image_ori_rows, image_ori_cols, image, Nr, Nc, 1);

  time[4] = std::chrono::steady_clock::now();

  //   SETUP

  // variables
  r1     = 0;      // top row index of ROI
  r2     = Nr - 1; // bottom row index of ROI
  c1     = 0;      // left column index of ROI
  c2     = Nc - 1; // right column index of ROI

  // ROI image size
  NeROI = (r2-r1+1)*(c2-c1+1);                      // number of elements in ROI, ROI size

  // allocate variables for surrounding pixels
  mem_size_i = sizeof(int) * Nr;                      //
  iN = (int *)malloc(mem_size_i) ;                    // north surrounding element
  iS = (int *)malloc(mem_size_i) ;                    // south surrounding element
  mem_size_j = sizeof(int) * Nc;                      //
  jW = (int *)malloc(mem_size_j) ;                    // west surrounding element
  jE = (int *)malloc(mem_size_j) ;                    // east surrounding element

  // N/S/W/E indices of surrounding pixels (every element of IMAGE)
  for (i=0; i<Nr; i++) {
    iN[i] = i-1;                            // holds index of IMAGE row above
    iS[i] = i+1;                            // holds index of IMAGE row below
  }
  for (j=0; j<Nc; j++) {
    jW[j] = j-1;                            // holds index of IMAGE column on the left
    jE[j] = j+1;                            // holds index of IMAGE column on the right
  }

  // N/S/W/E boundary conditions, fix surrounding indices outside boundary of image
  iN[0]    = 0;                             // changes IMAGE top row index from -1 to 0
  iS[Nr-1] = Nr-1;                          // changes IMAGE bottom row index from Nr to Nr-1 
  jW[0]    = 0;                             // changes IMAGE leftmost column index from -1 to 0
  jE[Nc-1] = Nc-1;                          // changes IMAGE rightmost column index from Nc to Nc-1

  fp *dN = (fp*) malloc (sizeof(fp)*Ne);
  fp *dS = (fp*) malloc (sizeof(fp)*Ne);
  fp *dW = (fp*) malloc (sizeof(fp)*Ne);
  fp *dE = (fp*) malloc (sizeof(fp)*Ne);
  fp *c = (fp*) malloc (sizeof(fp)*Ne);
  fp *sums = (fp*) malloc (sizeof(fp)*Ne);
  fp *sums2 = (fp*) malloc (sizeof(fp)*Ne);

  time[5] = std::chrono::steady_clock::now();

  time[6] = std::chrono::steady_clock::now();

  for (int ei = 0; ei < Ne; ei++)
    image[ei] = expf(image[ei]/(fp)255); // exponentiate input IMAGE

  time[7] = std::chrono::steady_clock::now();

  for (iter=0; iter<niter; iter++){ // do for the number of iterations input parameter
    for (int ei = 0; ei < Ne; ei++) {
      sums[ei] = image[ei];
      sums2[ei] = image[ei] * image[ei];
    }
    reduce_statistics(sums, sums2, Ne);

    // calculate statistics

    meanROI  = sums[0] / (fp)(NeROI); // gets mean (average) value of element in ROI
    meanROI2 = meanROI * meanROI;
    varROI = (sums2[0] / (fp)(NeROI)) - meanROI2; // gets variance of ROI                
    q0sqr = varROI / meanROI2; // gets standard deviation of ROI

    // set arguments that were uptaded in this loop
    for (int ei = 0; ei < Ne; ei++) {
      // figure out row/col location in new matrix
      int row = (ei+1) % Nr - 1; // (0-n) row
      int col = (ei+1) / Nr + 1 - 1; // (0-n) column
      if((ei+1) % Nr == 0){
        row = Nr - 1;
        col = col - 1;
      }

      // directional derivatives, ICOV, diffusion coefficent
      fp d_Jc = image[ei];                            // get value of the current element

      // directional derivates (every element of IMAGE)(try to copy to shared memory or temp files)
      fp N_loc = image[iN[row] + Nr*col] - d_Jc;            // north direction derivative
      fp S_loc = image[iS[row] + Nr*col] - d_Jc;            // south direction derivative
      fp W_loc = image[row + Nr*jW[col]] - d_Jc;            // west direction derivative
      fp E_loc = image[row + Nr*jE[col]] - d_Jc;            // east direction derivative

      // normalized discrete gradient mag squared (equ 52,53)
      fp d_G2 = (N_loc*N_loc + S_loc*S_loc + W_loc*W_loc + E_loc*E_loc) / (d_Jc*d_Jc);  // gradient (based on derivatives)

      // normalized discrete laplacian (equ 54)
      fp d_L = (N_loc + S_loc + W_loc + E_loc) / d_Jc;      // laplacian (based on derivatives)

      // ICOV (equ 31/35)
      fp d_num  = ((fp)0.5*d_G2) - (((fp)1.0/(fp)16.0)*(d_L*d_L)) ;            // num (based on gradient and laplacian)
      fp d_den  = (fp)1 + ((fp)0.25*d_L);                        // den (based on laplacian)
      fp d_qsqr = d_num/(d_den*d_den);                    // qsqr (based on num and den)

      // diffusion coefficent (equ 33) (every element of IMAGE)
      d_den = (d_qsqr-q0sqr) / (q0sqr * (1+q0sqr)) ;        // den (based on qsqr and q0sqr)
      fp d_c_loc = (fp)1.0 / ((fp)1.0+d_den) ;                    // diffusion coefficient (based on den)

      // saturate diffusion coefficent to 0-1 range
      if (d_c_loc < 0){                          // if diffusion coefficient < 0
        d_c_loc = 0;                          // ... set to 0
      }
      else if (d_c_loc > 1){                        // if diffusion coefficient > 1
        d_c_loc = 1;                          // ... set to 1
      }

      // save data to global memory
      dN[ei] = N_loc; 
      dS[ei] = S_loc; 
      dW[ei] = W_loc; 
      dE[ei] = E_loc;
      c[ei] = d_c_loc;
    }

    for (int ei = 0; ei < Ne; ei++){              // make sure that only threads matching jobs run
      // figure out row/col location in new matrix
      int row = (ei+1) % Nr - 1;  // (0-n) row
      int col = (ei+1) / Nr ;     // (0-n) column
      if((ei+1) % Nr == 0){
        row = Nr - 1;
        col = col - 1;
      }

      // diffusion coefficent
      fp d_cN = c[ei];  // north diffusion coefficient
      fp d_cS = c[iS[row] + Nr*col];  // south diffusion coefficient
      fp d_cW = c[ei];  // west diffusion coefficient
      fp d_cE = c[row + Nr * jE[col]];  // east diffusion coefficient

      // divergence (equ 58)
      fp d_D = d_cN*dN[ei] + d_cS*dS[ei] + d_cW*dW[ei] + d_cE*dE[ei];

      // image update (equ 61) (every element of IMAGE)
      image[ei] += (fp)0.25*lambda*d_D; // updates image (based on input time step and divergence)
    }
  }

  time[8] = std::chrono::steady_clock::now();

  //   Compress Kernel - SCALE IMAGE UP FROM 0-1 TO 0-255 AND COMPRESS

  for (int ei = 0; ei < Ne; ei++)
    image[ei] = logf(image[ei])*(fp)255; // compress image back to original scale

  time[9] = std::chrono::steady_clock::now();

  time[10] = std::chrono::steady_clock::now();

  //   WRITE OUTPUT IMAGE TO FILE

  write_graphics(
      "./image_out.pgm",
      image,
      Nr,
      Nc,
      1,
      255);

  time[11] = std::chrono::steady_clock::now();

  //   FREE MEMORY
  
  free(image_ori);
  free(image);
  free(iN); 
  free(iS); 
  free(jW); 
  free(jE);

  time[12] = std::chrono::steady_clock::now();

  //  DISPLAY TIMING

  printf("Time spent in different stages of the application:\n");
  long etime[13];
  for (int i = 0; i <= 11; i++) {
    etime[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(time[i+1] - time[i]).count();
  }
  etime[12] = std::chrono::duration_cast<std::chrono::nanoseconds>(time[12] - time[0]).count();

  printf("%15.12f s, %15.12f %% : SETUP VARIABLES\n",
         etime[0] * 1e-9, etime[0] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : READ COMMAND LINE PARAMETERS\n",
         etime[1] * 1e-9, etime[1] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : READ IMAGE FROM FILE\n",
         etime[2] * 1e-9, etime[2] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : RESIZE IMAGE\n", 
         etime[3] * 1e-9, etime[3] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : CPU SETUP, MEMORY ALLOCATION\n",
         etime[4] * 1e-9, etime[4] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : PREPARE SERIAL DATA\n",
         etime[5] * 1e-9, etime[5] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : EXTRACT IMAGE\n", 
         etime[6] * 1e-9, etime[6] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : COMPUTE (%d iterations)\n", 
         etime[7] * 1e-9, etime[7] * 100.0 / etime[12], niter);
  printf("%15.12f s, %15.12f %% : COMPRESS IMAGE\n", 
         etime[8] * 1e-9, etime[8] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : FINALIZE SERIAL DATA\n",
         etime[9] * 1e-9, etime[9] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : SAVE IMAGE INTO FILE\n", 
         etime[10] * 1e-9, etime[10] * 100.0 / etime[12]);
  printf("%15.12f s, %15.12f %% : FREE MEMORY\n", 
         etime[11] * 1e-9, etime[11] * 100.0 / etime[12]);
  printf("Total time:\n");
  printf("%.12f s\n", etime[12] * 1e-9);

  return 0;
}
