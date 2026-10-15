/***********************************************************************
 * PathFinder uses dynamic programming to find a path on a 2-D grid with
 * the smallest accumulated weights, taking straight or diagonal steps.
 * The source kernel uses pyramid ghost zones (Rodinia PathFinder).
 ***********************************************************************/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <new>
#include <string>
#include <vector>

#define HALO 1
#define M_SEED 9
#define IN_RANGE(x, low, high) ((x)>=(low) && (x)<=(high))
#define MIN(a,b) ((a)<=(b)?(a):(b))
static constexpr int lws=250;

// Every source team, including completely inactive teams, and every 250-lane
// barrier phase executes. There is intentionally no dead-team early return.
bool pyramid(const int* gpuWall,const int* gpuSrc,int* gpuResult,int* outputBuffer,
             int iteration,int theHalo,int borderCols,int cols,int t,int gws) {
  bool safe=true;
  for(int bx=0;bx<gws;++bx) {
    int prev[lws],result[lws];
    int xidx[lws],W[lws],E[lws];
    bool valid[lws],computed[lws];
    const int small_block_cols=lws-iteration*theHalo*2;
    const int blkX=small_block_cols*bx-borderCols;
    const int blkXmax=blkX+lws-1;
    const int validXmin=blkX<0 ? -blkX:0;
    const int validXmax=blkXmax>cols-1 ? lws-1-(blkXmax-cols+1):lws-1;
    for(int tx=0;tx<lws;++tx) {
      xidx[tx]=blkX+tx;
      W[tx]=tx-1; E[tx]=tx+1;
      W[tx]=W[tx]<validXmin ? validXmin:W[tx];
      E[tx]=E[tx]>validXmax ? validXmax:E[tx];
      valid[tx]=IN_RANGE(tx,validXmin,validXmax);
      if(IN_RANGE(xidx[tx],0,cols-1)) prev[tx]=gpuSrc[xidx[tx]];
    } // initial source barrier
    for(int i=0;i<iteration;++i) {
      for(int tx=0;tx<lws;++tx) {
        computed[tx]=false;
        if(IN_RANGE(tx,i+1,lws-i-2) && valid[tx]) {
          computed[tx]=true;
          int left=prev[W[tx]],up=prev[tx],right=prev[E[tx]];
          int shortest=MIN(left,up); shortest=MIN(shortest,right);
          const int index=cols*(t+i)+xidx[tx];
          result[tx]=shortest+gpuWall[index];
          if(tx==11 && i==0) {
            const int bufIndex=gpuSrc[xidx[tx]];
            // Original fixed debug buffer must not become an OOB write.
            if(bufIndex<0 || bufIndex>=16384) safe=false;
            else outputBuffer[bufIndex]=1;
          }
        }
      } // all lanes computed before any shared-prev update
      if(i==iteration-1) break;
      for(int tx=0;tx<lws;++tx) if(computed[tx]) prev[tx]=result[tx];
      // second barrier before any lane starts the next temporal iteration
    }
    for(int tx=0;tx<lws;++tx) if(computed[tx]) gpuResult[xidx[tx]]=result[tx];
  }
  return safe;
}

static bool positive(const char* text,int& value) {
  errno=0; char* end=nullptr; const long n=strtol(text,&end,10);
  if(errno || end==text || *end || n<=0 || n>INT_MAX) return false;
  value=static_cast<int>(n); return true;
}
static bool save(const char* dir,const char* name,const void* ptr,size_t bytes) {
  if(!dir) return true;
  const std::string path=std::string(dir)+"/"+name;
  FILE* fp=fopen(path.c_str(),"wb"); if(!fp) return false;
  const bool ok=fwrite(ptr,1,bytes,fp)==bytes;
  return fclose(fp)==0 && ok;
}
int main(int argc,char** argv) {
  int cols,rows,pyramid_height;
  if(argc!=4 || !positive(argv[1],cols) || !positive(argv[2],rows) || !positive(argv[3],pyramid_height)) {
    printf("Usage: %s <column length> <row length> <pyramid_height>\n",argv[0]); return 1;
  }
  const int64_t cells=static_cast<int64_t>(cols)*rows;
  if(cells>INT_MAX || static_cast<int64_t>(rows)*9>INT_MAX) {
    fprintf(stderr,"Original signed-int wall/cost indexing would overflow\n"); return 1;
  }
  const int size=static_cast<int>(cells),gws=size/lws;
  const int max_iteration=MIN(pyramid_height,rows-1);
  if(rows>1 && (max_iteration>=125 || gws==0 ||
      static_cast<int64_t>(gws)*(lws-2*max_iteration)<static_cast<int64_t>(cols)+pyramid_height-max_iteration)) {
    fprintf(stderr,"Original pyramid has empty interior or insufficient source teams/halo coverage\n"); return 1;
  }
  int* data=new(std::nothrow) int[size];
  int** wall=new(std::nothrow) int*[rows];
  int* result=new(std::nothrow) int[cols];
  if(!data || !wall || !result) {delete[]data;delete[]wall;delete[]result;return 2;}
  for(int row=0;row<rows;++row) wall[row]=data+cols*row;
  srand(M_SEED);
  for(int row=0;row<rows;++row) for(int col=0;col<cols;++col) wall[row][col]=rand()%10;
#ifdef BENCH_PRINT
  for(int row=0;row<rows;++row) {for(int col=0;col<cols;++col) printf("%d ",wall[row][col]);printf("\n");}
#endif
  const int borderCols=pyramid_height*HALO;
  int* outputBuffer=static_cast<int*>(calloc(16384,sizeof(int)));
  if(!outputBuffer) {delete[]data;delete[]wall;delete[]result;return 2;}
  const char* evidence=getenv("PATHFINDER_EVIDENCE_DIR");
  const int launches=rows>1 ? (rows-2)/pyramid_height+1:0;
  std::vector<int> selected;
  for(int stage=0;stage<launches;++stage)
    if(stage==0 || stage==1 || stage==launches/2 || stage==launches-2 || stage==launches-1) selected.push_back(stage);
  std::vector<int> snapshots(evidence ? selected.size()*static_cast<size_t>(cols):0);
  // Original device/offload region starts before buffer allocation and copy.
  auto start=std::chrono::steady_clock::now();
  const int* gpuWall=data+cols;
  int* gpuSrc=static_cast<int*>(malloc(sizeof(int)*cols));
  int* gpuResult=static_cast<int*>(malloc(sizeof(int)*cols));
  if(!gpuSrc || !gpuResult) {free(gpuSrc);free(gpuResult);free(outputBuffer);delete[]data;delete[]wall;delete[]result;return 2;}
  memcpy(gpuSrc,data,cols*sizeof(int));
  auto kstart=std::chrono::steady_clock::now();
  long long evidence_ns=0;
  bool safe=true;
  int completed=0;
  size_t next_snapshot=0;
  for(int t=0;t<rows-1;t+=pyramid_height) {
    const int iteration=MIN(pyramid_height,rows-t-1);
    safe=pyramid(gpuWall,gpuSrc,gpuResult,outputBuffer,iteration,HALO,borderCols,cols,t,gws) && safe;
    int* temp=gpuResult;gpuResult=gpuSrc;gpuSrc=temp;
    if(evidence && next_snapshot<selected.size() && completed==selected[next_snapshot]) {
      const auto capture_start=std::chrono::steady_clock::now();
      memcpy(snapshots.data()+next_snapshot*cols,gpuSrc,cols*sizeof(int));
      evidence_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-capture_start).count();
      ++next_snapshot;
    }
    ++completed;
  }
  auto kend=std::chrono::steady_clock::now();
  const auto ktime=std::chrono::duration_cast<std::chrono::nanoseconds>(kend-kstart).count()-evidence_ns;
  printf("Total kernel execution time: %lf (s)\n",ktime*1e-9);
  auto end=std::chrono::steady_clock::now();
  const auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count()-evidence_ns;
  printf("Device offloading time = %lf (s)\n",time*1e-9);
  outputBuffer[16383]='\0';
#ifdef BENCH_PRINT
  for(int i=0;i<cols;++i) printf("%d ",data[i]);
  printf("\n");
  for(int i=0;i<cols;++i) printf("%d ",gpuSrc[i]);
  printf("\n");
#endif
  bool ok=safe && completed==launches;
  if(!save(evidence,"wall.bin",data,sizeof(int)*size) || !save(evidence,"final.bin",gpuSrc,sizeof(int)*cols) ||
     !save(evidence,"debug.bin",outputBuffer,16384*sizeof(int)) ||
     !save(evidence,"snapshots.bin",snapshots.data(),snapshots.size()*sizeof(int))) ok=false;
  std::string stage_rows="[";
  for(size_t i=0;i<selected.size();++i) {if(i) stage_rows+=",";stage_rows+=std::to_string(MIN((static_cast<int64_t>(selected[i])+1)*pyramid_height,rows-1));}
  stage_rows+="]";
  const std::string counts="{\"cols\":"+std::to_string(cols)+",\"rows\":"+std::to_string(rows)+
    ",\"pyramid_height\":"+std::to_string(pyramid_height)+",\"teams_per_launch\":"+std::to_string(gws)+
    ",\"lanes\":250,\"completed_launches\":"+std::to_string(completed)+",\"row_steps\":"+std::to_string(rows-1)+
    ",\"seed\":9,\"snapshot_rows\":"+stage_rows+",\"safe_debug\":"+(safe?"true":"false")+"}\n";
  if(!save(evidence,"counts.json",counts.data(),counts.size())) ok=false;
  if(!ok) fprintf(stderr,"Pathfinder validation/evidence/debug-domain failure\n");
  delete[]data;delete[]wall;delete[]result;free(outputBuffer);free(gpuSrc);free(gpuResult);
  return ok ? 0:3;
}
