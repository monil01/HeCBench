#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <dirent.h>

#include "frna.h"
#include "fbase.h"
#include "util.h"

static const char Usage[] =
  "Usage: %s [options] <sequence, or file containing one> <output file>\n"
  "\n"
  "options:\n"
  "-h:        show this message\n"
  "-d:        use DNA parameters\n"
  "the output file is a fold save file\n"
  "to perform traceback for structures, run the refold program on this file";

int main(int argc, char **argv)
{
  const char *cmd = *argv;
  int use_dna_fparams = 0;
  /* process command-line arguments */
  int c;
  while ((c = getopt(argc, argv, "hd")) != EOF)
    if (c == 'h')
      die(Usage,cmd);
    else if (c == 'd')
      use_dna_fparams = 1;
    else
      die(Usage,cmd);
  argc -= optind;
  argv += optind;
  if (argc != 2)
    die(Usage,cmd);
  /* get sequence */
  const char *input = *argv;
#ifdef FRNA_DATA_DIR
  /* Preserve original Make argv without writing into the reference tree. */
  if (!strcmp(input, "../prna-cuda/HIV1-NL43.seq") && access(input, R_OK))
    input = FRNA_DATA_DIR "/HIV1-NL43.seq";
#endif
  char *seq = fsequence(input);
  char *outfile = argv[1];
  /* read fparameters */
  struct fparam par;
  
  const char *path = getenv("DATAPATH");
#ifdef FRNA_DATA_DIR
  if (!path) path = FRNA_DATA_DIR "/data_tables";
#endif
  if (!path)
    die("%s: need to set environment variable $DATAPATH", cmd);
  fparam_read_from_text(path, use_dna_fparams, &par);
 
  /* calculate partition function */
  frna_t p = frna_new(seq, &par);
  frna_write(p, outfile);

  /* cleanup */
  frna_delete(p);
  free(seq);

  return 0;
}
