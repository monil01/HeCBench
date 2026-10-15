/*
 Condition-dependent Correlation Subgroups (CCS)
 Description: Biclustering has been emerged as a powerful tool for
 identification of a group of co-expressed genes under a subset
 of experimental conditions (measurements) present in a gene
 expression dataset.  In this program we implemented CCS biclustering.

 Developer: Dr. Anindya Bhattacharya and Dr. Yan Cui, UTHSC, Memphis, TN, USA
 Email: anindyamail123@gmail.com; ycui2@uthsc.edu

 Note: The minimum number of genes and the samples per bicluster is 10.
 User can alter the minimum size by changing the values for 'mingene'
 and 'minsample' defined in "ccs.h" file for minimum number of genes and samples
 respectively.
*/

#include <chrono>
#include "ccs.h"


#include <cerrno>
#include <climits>
#include <vector>
static int integer(const char *s,int lo,int hi) {
  errno=0;char *end=nullptr;long x=strtol(s,&end,10);
  if(errno||end==s||*end||x<lo||x>hi) throw std::runtime_error("invalid integer argument");
  return int(x);
}
static float number(const char *s,float lo,float hi) {
  errno=0;char *end=nullptr;float x=strtof(s,&end);
  if(errno||end==s||*end||!std::isfinite(x)||x<lo||x>hi) throw std::runtime_error("invalid numeric argument");
  return x;
}
static void dump(FILE *f,const void *p,size_t size,size_t count) {
  if(fwrite(p,size,count,f)!=count) throw std::runtime_error("snapshot write failed");
}
int main(int argc, char *argv[])
{
 try {
  FILE *in,*out;
  struct gn *gene;
  char **Hd;
  char *infile,*outfile;
  int c, errflag;
  int maxbcn=MAXB;
  int print_type=0;
  int repeat=0;
  int i,n,D;
  extern char *optarg;
  float thr;
  struct bicl *bicluster;
  float overlap=100.f;

  infile = outfile = NULL;
  in = out = NULL;

  errflag = n = D = 0;
  thr = 0.f;
  const char *capture_path=getenv("CCS_DUMP");
  ccs_capture=capture_path && *capture_path;

  while ((c = getopt(argc, argv, "ht:m:r:i:p:o:g:?")) != -1)
  {
    switch(c)
    {
      case 'h': // help
        printUsage();
        exit(0);
      case 't': // threshold value
        thr = number(optarg,0,1);
        break;
      case 'm': // maximum number of bicluster search
        maxbcn = integer(optarg,1,INT_MAX);
        break;
      case 'r': // kernel repeat times
        repeat = integer(optarg,1,INT_MAX);
        break;
      case 'g': // output file format
        overlap = number(optarg,0,100);
        break;
      case 'p': // output file format
        print_type = integer(optarg,INT_MIN,INT_MAX);
        break;
      case 'i': // the input expression file
        infile = optarg;
        break;
      case 'o': // the output file
        outfile = optarg;
        break;
      case ':':       /* -f or -o without operand */
        printf("Option -%c requires an operand\n", optopt);
        errflag++;
        break;
      case '?':
        fprintf(stderr,"Unrecognized option: -%c\n", optopt);
        errflag++;
    }
  }

  if (repeat<=0 || optind<argc) throw std::runtime_error("positive -r repetitions required; no positional arguments");
  if (infile && outfile && strcmp(infile,outfile)==0) throw std::runtime_error("input and output must differ");

  if (thr == 0)
  {
    fprintf(stderr,"***** WARNING: Threshold Theta (corr coeff) "
        "value assumed to be ZERO (0)\n");
  }

  if (outfile == NULL)
  {
    fprintf(stderr,"***** WARNING: Output file assumed to be STDOUT\n");
    out = stdout;
  }
  else if ((out = fopen(outfile,"w")) == NULL) //write open bicluster file
  {
    fprintf(stderr,"***** ERROR: Unable to open Output file %s\n",outfile);
    errflag++;
  }

  if ((thr < 0) || (thr > 1))
  {
    fprintf(stderr,"***** ERROR: Threshold Theta (corr coeff) "
        "must be between 0.0-1.0\n");
  }

  if (infile == NULL)
  {
    fprintf(stderr,"***** ERROR: Input file not defined\n");
    errflag++;
  }
  else if ((in = fopen(infile,"r")) == NULL)  //open gene file
  {
    fprintf(stderr,"***** ERROR: Unable to open Input %s\n", infile);
    errflag++;
  }

  if (errflag)
  {
    printUsage();
    exit(1);
  }

  getmatrixsize(in,&n,&D);
  in=nullptr;
  printf("Number of rows=%d\tNumber of columns=%d\n",n,D);

  if(maxbcn>n) maxbcn=n;
  if(n>INT_MAX/(D+1)||n>INT_MAX/maxbcn)
    throw std::runtime_error("matrix exceeds source integer indexing range");

  gene = (struct gn *)calloc(n,sizeof(struct gn));
  Hd = (char **)calloc(D+1,sizeof(char *));

  for (i = 0; i < n; i++)
    gene[i].x = (float *)calloc(D+1,sizeof(float));

  bicluster = (struct bicl *)calloc(maxbcn,sizeof(struct bicl));
  for (i = 0; i < maxbcn; i++)
  {
    bicluster[i].sample = (char *)calloc(D,sizeof(char));
    bicluster[i].data = (char *)calloc(n,sizeof(char));
  }

  // initialize the gene data
  readgene(infile,gene,Hd,n,D);

  auto start = std::chrono::steady_clock::now();

  float *d_gene = (float*) malloc (sizeof(float) * n * (D+1));

  for (i = 0; i < n; i++) {
    memcpy(d_gene+i*(D+1), gene[i].x, sizeof(float)*(D+1));
  }

  float *d_bc_score = (float*) malloc (sizeof(float)*maxbcn);

  int *d_bc_datacount = (int*) malloc (sizeof(int)*maxbcn);

  int *d_bc_samplecount = (int*) malloc (sizeof(int)*maxbcn);

  char *d_bc_sample = (char*) malloc (sizeof(char)*D*maxbcn);

  char *d_bc_sample_tmp = (char*) malloc (sizeof(char)*D*maxbcn);

  char *d_bc_data = (char*) malloc (sizeof(char)*n*maxbcn);

  char *d_bc_data_tmp = (char*) malloc (sizeof(char)*n*maxbcn);

  {
    auto kstart = std::chrono::steady_clock::now();

    for (i = 0; i < repeat; i++) {
      compute_bicluster (
        d_gene,
        n,maxbcn,D,thr,
        d_bc_sample,
        d_bc_data,
        d_bc_score,
        d_bc_datacount,
        d_bc_samplecount,
        d_bc_sample_tmp,
        d_bc_data_tmp);
    }

    auto kend = std::chrono::steady_clock::now();
    auto ktime = std::chrono::duration_cast<std::chrono::nanoseconds>(kend - kstart).count();
    printf("Average kernel execution time %f (s)\n", ktime * 1e-9f / repeat);
  }

  for(i=0; i<maxbcn; i++) {
    memcpy(bicluster[i].sample, d_bc_sample+D*i, sizeof(char)*D);
    memcpy(bicluster[i].data, d_bc_data+n*i, sizeof(char)*n);
  }

  for(i=0; i<maxbcn; i++) {
    bicluster[i].score=d_bc_score[i];
    bicluster[i].datacount=d_bc_datacount[i];
    bicluster[i].samplecount=d_bc_samplecount[i];
  }


  FILE *snapshot=nullptr;
  const char *snapshot_path=getenv("CCS_DUMP");
  if(snapshot_path && *snapshot_path) {
    snapshot=fopen(snapshot_path,"wb");
    if(!snapshot) throw std::runtime_error("cannot open CCS_DUMP");
    int header[5]={0x43435331,n,D,maxbcn,repeat};
    dump(snapshot,header,sizeof(int),5);
    dump(snapshot,&thr,sizeof(float),1);
    dump(snapshot,&overlap,sizeof(float),1);
    dump(snapshot,&ccs_coverage,sizeof(Coverage),1);
    dump(snapshot,d_gene,sizeof(float),size_t(n)*(D+1));
    for(int q=0;q<n;++q) dump(snapshot,&gene[q].indx,sizeof(int),1);
    dump(snapshot,d_bc_score,sizeof(float),maxbcn);
    dump(snapshot,d_bc_datacount,sizeof(int),maxbcn);
    dump(snapshot,d_bc_samplecount,sizeof(int),maxbcn);
    dump(snapshot,d_bc_sample,sizeof(char),size_t(D)*maxbcn);
    dump(snapshot,d_bc_data,sizeof(char),size_t(n)*maxbcn);
    dump(snapshot,d_bc_sample_tmp,sizeof(char),size_t(D)*maxbcn);
    dump(snapshot,d_bc_data_tmp,sizeof(char),size_t(n)*maxbcn);
  }

  printbicluster(out,gene,Hd,n,D,maxbcn,thr,bicluster,print_type,overlap);
  if(snapshot) {
    for(int q=0;q<maxbcn;++q) {
      dump(snapshot,&bicluster[q].score,sizeof(float),1);
      dump(snapshot,&bicluster[q].datacount,sizeof(int),1);
      dump(snapshot,&bicluster[q].samplecount,sizeof(int),1);
      dump(snapshot,bicluster[q].sample,sizeof(char),D);
      dump(snapshot,bicluster[q].data,sizeof(char),n);
    }
    uint64_t trace_count=ccs_pair_trace.size();
    dump(snapshot,&trace_count,sizeof(trace_count),1);
    dump(snapshot,ccs_pair_trace.data(),sizeof(PairTrace),ccs_pair_trace.size());
    if(fclose(snapshot)) throw std::runtime_error("snapshot close failed");
  }


  for (i = 0; i < n; i++) {
    free(gene[i].x);
    free(gene[i].id);
  }
  free(gene);
  for (i = 0; i < D+1; i++) free(Hd[i]);
  free(Hd);

  for (i = 0; i < maxbcn; i++) {
    free(bicluster[i].sample);
    free(bicluster[i].data);
  }

  free(d_gene);
  free(d_bc_score);
  free(d_bc_datacount);
  free(d_bc_samplecount);
  free(d_bc_sample);
  free(d_bc_sample_tmp);
  free(d_bc_data);
  free(d_bc_data_tmp);
  free(bicluster);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Elapsed time = %f (s)\n", time * 1e-9f);
  if (print_type==0) fprintf(out,"\n\nElapsed time = %f s\n", time * 1e-9f);
  if (out) fclose(out);

  return 0;
 } catch(const std::exception &e) {
   fprintf(stderr,"CCS error: %s\n",e.what());
   return 1;
 }
}
