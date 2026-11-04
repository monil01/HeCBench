#include <stdio.h>
#include <cmath>
#include "file.h"

//  WRITE FUNCTION

void write_file(
    const char* filename,
    fp* input, 
    int data_rows, 
    int data_cols, 
    int major,
    int data_range){

  //=====================================================================
  //  VARIABLES
  //=====================================================================

  FILE* fid;
  int i, j;

  //=====================================================================
  //  CREATE/OPEN FILE FOR WRITING
  //=====================================================================

  fid = fopen(filename, "w");
  if( fid == NULL ){
    printf( "ERROR: The file %s was not created/opened for writing\n", filename );
    fflush(0);
    return;
  }

  //=====================================================================
  //  WRITE VALUES TO THE FILE
  //=====================================================================

  // if matrix is saved row major in memory (C)
  if(major==0){
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fprintf(fid, "%f ", (fp)input[i*data_cols+j]);
      }
      fprintf(fid, "\n");
    }
  }
  // if matrix is saved column major in memory (MATLAB)
  else{
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fprintf(fid, "%f ", (fp)input[j*data_rows+i]);
      }
      fprintf(fid, "\n");
    }
  }

  //=====================================================================
  //  CLOSE FILE
  //=====================================================================

  fclose(fid);
}

//  READ FUNCTION

int read_file(
    const char* filename,
    fp* input,
    int data_rows, 
    int data_cols,
    int major,
    int legacy_parameter_tail){

  //=====================================================================
  //  VARIABLES
  //=====================================================================

  FILE* fid;
  int i, j;
  fp temp;

  //=====================================================================
  //  OPEN FILE FOR READING
  //=====================================================================

  fid = fopen(filename, "r");
  if( fid == NULL ){
    printf( "ERROR: The file %s was not opened for reading\n", filename );
    fflush(0);
    return 0;
  }

  //=====================================================================
  //  READ VALUES FROM THE FILE
  //=====================================================================

  if(major==0){                                // if matrix is saved row major in memory (C)
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        int scanned = fscanf(fid, "%f", &temp);
        if (scanned != 1) {
          // The authentic16-value file uses the original author CPU schema.
          if (!(legacy_parameter_tail && data_rows == 18 && data_cols == 1 &&
                i == 16 && scanned == EOF)) {
            fprintf(stderr, "ERROR: malformed or incomplete input %s\n", filename);
            fclose(fid); return 0;
          }
          // CPU16: cycleLength, then three five-field CaM compartments.
          // Internal18: the compartments, cycleLength, K, Mg. Complete18
          // input retains this existing layout; only the16-value adapter maps.
          fp cycle_length = input[0];
          for (int field = 0; field < 15; ++field) input[field] = input[field+1];
          input[15] = cycle_length;
          input[16] = 135; // Original author CPU fixed intracellular K.
          input[17] = 1;   // Original author CPU fixed intracellular Mg.
          fprintf(stderr, "NOTE: author CPU16 parameters normalized to internal18 schema (K135/Mg1)\n");
          i = data_rows - 1;
          break;
        }
        if (!std::isfinite(temp)) { fclose(fid); return 0; }
        input[i*data_cols+j] = (fp)temp;
      }
    }
  }
  else{                                        // if matrix is saved column major in memory (MATLAB)
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        if (fscanf(fid, "%f", &temp) != 1 || !std::isfinite(temp)) {
          fclose(fid); return 0;
        }
        input[j*data_rows+i] = (fp)temp;
      }
    }
  }

  //=====================================================================
  //  CLOSE FILE
  //=====================================================================

  char extra;
  int trailing = fscanf(fid, " %c", &extra);
  int failed = ferror(fid);
  fclose(fid);
  if (trailing != EOF || failed) {
    fprintf(stderr, "ERROR: trailing input in %s\n", filename); return 0;
  }
  return 1;
}
