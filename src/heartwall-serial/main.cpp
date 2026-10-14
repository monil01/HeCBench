//========================================================================================================================================================================================================200
//======================================================================================================================================================150
//====================================================================================================100
//==================================================50

//========================================================================================================================================================================================================200
//  DEFINE / INCLUDE
//========================================================================================================================================================================================================200

//======================================================================================================================================================150
//  LIBRARIES
//======================================================================================================================================================150

#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <chrono>
#include <errno.h>
#include <limits.h>
#include <sys/stat.h>

#include "main.h"                // (in the main program folder)  needed to recognized input parameters
#include "file.h"

//======================================================================================================================================================150
//  MAIN FUNCTION HEADER
//======================================================================================================================================================150


//======================================================================================================================================================150
//  UTILITIES
//======================================================================================================================================================150

#include "./util/avi/avilib.h"          // (in directory)              needed by avi functions
#include "./util/avi/avimod.h"          // (in directory)              needed by avi functions

//======================================================================================================================================================150
//  KERNEL
//======================================================================================================================================================150

uint64_t
kernel_gpu_wrapper(params_common common,
                   int* endoRow,
                   int* endoCol,
                   int* tEndoRowLoc,
                   int* tEndoColLoc,
                   int* epiRow,
                   int* epiCol,
                   int* tEpiRowLoc,
                   int* tEpiColLoc,
                   avi_t* frames);

//======================================================================================================================================================150
//  END
//======================================================================================================================================================150

//========================================================================================================================================================================================================200
//  MAIN FUNCTION
//========================================================================================================================================================================================================200

int main(int argc, char* argv []){

  if (argc != 2) {
    fprintf(stderr, "ERROR: expected number of frames to process\n"); return 1;
  }
  errno = 0; char* end;
  long requested = strtol(argv[1], &end, 10);
  if (errno || end == argv[1] || *end || requested < 0 || requested > INT_MAX) {
    fprintf(stderr, "ERROR: invalid frame count\n"); return 1;
  }

  printf("Workgroup size of kernel = %d \n", NUMBER_THREADS);
  //======================================================================================================================================================150
  //  VARIABLES
  //======================================================================================================================================================150

  // time
  std::chrono::steady_clock::time_point time0,
                                        time1,
                                        time2,
                                        time3,
                                        time4,
                                        time5;

  avi_t* frames;

  time0 = std::chrono::steady_clock::now();

  //======================================================================================================================================================150
  //  STRUCTURES, GLOBAL STRUCTURE VARIABLES
  //======================================================================================================================================================150

  params_common common = {};
  common.common_mem = sizeof(params_common);

  //======================================================================================================================================================150
  //   FRAME INFO
  //======================================================================================================================================================150

  // variables
  char* video_file_name;

  // open movie file
  video_file_name = (char *) "../data/heartwall/test.avi";
  FILE* probe = fopen(video_file_name, "rb");
  if (probe) fclose(probe);
  else video_file_name = (char *) "data/test.avi";
  frames = (avi_t*)AVI_open_input_file(video_file_name, 1);                            // added casting
  if (frames == NULL)  {
    AVI_print_error((char *) "Error with AVI_open_input_file");
    return -1;
  }

  // dimensions
  common.no_frames = AVI_video_frames(frames);
  common.frame_rows = AVI_video_height(frames);
  common.frame_cols = AVI_video_width(frames);
  if (common.no_frames <= 0 || common.no_frames > 100000 ||
      common.frame_rows <= 0 || common.frame_rows > 8192 ||
      common.frame_cols <= 0 || common.frame_cols > 8192) {
    fprintf(stderr, "ERROR: unsupported AVI dimensions/frame count\n"); AVI_close(frames); return 1;
  }
  common.frame_elem = common.frame_rows * common.frame_cols;
  common.frame_mem = sizeof(fp) * common.frame_elem;
  struct stat video_stat;
  if (fstat(frames->fdes, &video_stat) != 0) { AVI_close(frames); return 1; }
  for (int f = 0; f < common.no_frames; ++f) {
    if (frames->video_index[f].len != common.frame_elem ||
        frames->video_index[f].pos > video_stat.st_size ||
        frames->video_index[f].len > video_stat.st_size - frames->video_index[f].pos) {
      fprintf(stderr, "ERROR: incomplete/non-grayscale AVI payload\n"); AVI_close(frames); return 1;
    }
  }

  time1 = std::chrono::steady_clock::now();

  //======================================================================================================================================================150
  //   CHECK INPUT ARGUMENTS
  //======================================================================================================================================================150

  if(argc!=2){
    printf("ERROR: missing argument (number of frames to process) or too many arguments\n");
    return 0;
  }
  else{
    common.frames_processed = static_cast<int>(requested);
    if(common.frames_processed<0 || common.frames_processed>common.no_frames){
      printf("ERROR: %d is an incorrect number of frames specified, select in the range of 0-%d\n",
             common.frames_processed, common.no_frames);
      AVI_close(frames); return 1;
    }
  }

  time2 = std::chrono::steady_clock::now();

  //======================================================================================================================================================150
  //  INPUTS
  //======================================================================================================================================================150

  //====================================================================================================100
  //  READ PARAMETERS FROM FILE
  //====================================================================================================100

  char* param_file_name = (char *) "../data/heartwall/input.txt";
  probe = fopen(param_file_name, "rb");
  if (probe) fclose(probe);
  else param_file_name = (char *) "data/input.txt";
  if (read_parameters(param_file_name,
                  &common.tSize,
                  &common.sSize,
                  &common.maxMove,
                  &common.alpha) != 0) { AVI_close(frames); return 1; }

  //====================================================================================================100
  //  READ SIZE OF INPUTS FROM FILE
  //====================================================================================================100

  if (read_header(param_file_name, &common.endoPoints, &common.epiPoints) != 0) {
    AVI_close(frames); return 1;
  }

  common.allPoints = common.endoPoints + common.epiPoints;

  //====================================================================================================100
  //  READ DATA FROM FILE
  //====================================================================================================100

  //==================================================50
  //  ENDO POINTS MEMORY ALLOCATION
  //==================================================50

  common.endo_mem = sizeof(int) * common.endoPoints;

  int* endoRow;
  endoRow = (int*)malloc(common.endo_mem);
  int* endoCol;
  endoCol = (int*)malloc(common.endo_mem);
  int* tEndoRowLoc;
  tEndoRowLoc = (int*)malloc(common.endo_mem * common.no_frames);
  int* tEndoColLoc;
  tEndoColLoc = (int*)malloc(common.endo_mem * common.no_frames);

  //==================================================50
  //  EPI POINTS MEMORY ALLOCATION
  //==================================================50

  common.epi_mem = sizeof(int) * common.epiPoints;

  int* epiRow;
  epiRow = (int *)malloc(common.epi_mem);
  int* epiCol;
  epiCol = (int *)malloc(common.epi_mem);
  int* tEpiRowLoc;
  tEpiRowLoc = (int *)malloc(common.epi_mem * common.no_frames);
  int* tEpiColLoc;
  tEpiColLoc = (int *)malloc(common.epi_mem * common.no_frames);
  if (!endoRow || !endoCol || !tEndoRowLoc || !tEndoColLoc ||
      !epiRow || !epiCol || !tEpiRowLoc || !tEpiColLoc) {
    free(endoRow); free(endoCol); free(tEndoRowLoc); free(tEndoColLoc);
    free(epiRow); free(epiCol); free(tEpiRowLoc); free(tEpiColLoc);
    AVI_close(frames); return 1;
  }

  //==================================================50
  //  READ DATA FROM FILE
  //==================================================50

  int input_status = read_data(param_file_name,
            common.endoPoints,
            endoRow,
            endoCol,
            common.epiPoints,
            epiRow,
            epiCol);
  for (int p = 0; p < common.allPoints && input_status == 0; ++p) {
    int row = p < common.endoPoints ? endoRow[p] : epiRow[p-common.endoPoints];
    int col = p < common.endoPoints ? endoCol[p] : epiCol[p-common.endoPoints];
    if (row <= common.sSize || col <= common.sSize ||
        row + common.sSize > common.frame_rows || col + common.sSize > common.frame_cols)
      input_status = -1;
  }
  if (input_status != 0) {
    fprintf(stderr, "ERROR: invalid tracker input/ROI\n");
    free(endoRow); free(endoCol); free(tEndoRowLoc); free(tEndoColLoc);
    free(epiRow); free(epiCol); free(tEpiRowLoc); free(tEpiColLoc);
    AVI_close(frames); return 1;
  }

  //==================================================50
  //  End
  //==================================================50

  //====================================================================================================100
  //  End
  //====================================================================================================100

  time3 = std::chrono::steady_clock::now();

  //======================================================================================================================================================150
  //  KERNELL WRAPPER CALL
  //======================================================================================================================================================150

  uint64_t kernelTime = kernel_gpu_wrapper(common,
                     endoRow,
                     endoCol,
                     tEndoRowLoc,
                     tEndoColLoc,
                     epiRow,
                     epiCol,
                     tEpiRowLoc,
                     tEpiColLoc,
                     frames);

  time4 = std::chrono::steady_clock::now();

  //==================================================50
  //  DUMP DATA TO FILE
  //==================================================50
  int output_status = 0;
#ifdef OUTPUT
  output_status = write_data("result.txt",
             common.no_frames,
             common.frames_processed,    
             common.endoPoints,
             tEndoRowLoc,
             tEndoColLoc,
             common.epiPoints,
             tEpiRowLoc,
             tEpiColLoc);

#endif
  //==================================================50
  //  End
  //==================================================50


  //======================================================================================================================================================150
  //  DEALLOCATION
  //======================================================================================================================================================150

  //====================================================================================================100
  // endo points
  //====================================================================================================100

  free(endoRow);
  free(endoCol);
  free(tEndoRowLoc);
  free(tEndoColLoc);

  //====================================================================================================100
  // epi points
  //====================================================================================================100

  free(epiRow);
  free(epiCol);
  free(tEpiRowLoc);
  free(tEpiColLoc);
  AVI_close(frames);

  //====================================================================================================100
  //  End
  //====================================================================================================100

  time5 = std::chrono::steady_clock::now();

  //======================================================================================================================================================150
  //  DISPLAY TIMING
  //======================================================================================================================================================150

  printf("Time spent in different stages of the application:\n");
  auto etime1 = std::chrono::duration_cast<std::chrono::nanoseconds>(time1 - time0).count();
  auto etime2 = std::chrono::duration_cast<std::chrono::nanoseconds>(time2 - time1).count();
  auto etime3 = std::chrono::duration_cast<std::chrono::nanoseconds>(time3 - time2).count();
  auto etime4 = std::chrono::duration_cast<std::chrono::nanoseconds>(time4 - time3).count();
  auto etime5 = std::chrono::duration_cast<std::chrono::nanoseconds>(time5 - time4).count();
  auto etime  = std::chrono::duration_cast<std::chrono::nanoseconds>(time5 - time0).count();

  printf("%15.12f s, %15.12f : READ INITIAL VIDEO FRAME\n",
         etime1 * 1e-9, etime1 * 100.0 / etime);
  printf("%15.12f s, %15.12f : READ COMMAND LINE PARAMETERS\n",
         etime2 * 1e-9, etime2 * 100.0 / etime);
  printf("%15.12f s, %15.12f : READ INPUTS FROM FILE\n",
         etime3 * 1e-9, etime3 * 100.0 / etime);
  printf("%15.12f s, %15.12f : SERIAL ALLOCATION, COPYING, COMPUTATION\n",
         etime4 * 1e-9, etime4 * 100.0 / etime);
  printf("%15.12f s, %15.12f : SERIAL KERNELS\n",
         kernelTime * 1e-9, kernelTime * 100.0  / etime);
  printf("%15.12f s, %15.12f : FREE MEMORY\n",
         etime5 * 1e-9, etime5 * 100.0 / etime);
  printf("Total time:\n");
  printf("%15.12f s\n", etime * 1e-9);

  //======================================================================================================================================================150
  //  End
  //======================================================================================================================================================150

  //========================================================================================================================================================================================================200
  //  End
  //========================================================================================================================================================================================================200

  return output_status == 0 ? 0 : 1;
}
