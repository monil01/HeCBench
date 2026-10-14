/*
 * Source CSV/BIN contract: first nonempty CSV line is a header (even numeric),
 * TRUNCATE removes rows to a multiple of 32. Valid token conversions remain
 * double strtod -> float, as in the source atof assignment. Reject undefined
 * empty/truncated/oversized/nonfinite input paths before numerical kernels.
 */
using namespace std;
static bool valid_shape(int D,int N) {
  return D>0 && D<=NUM_DIMENSIONS && N>0 && size_t(D)*N<=INT_MAX;
}
float* readBIN(char* f,int* ndims,int* nevents) {
  FILE* fin=fopen(f,"rb");
  if (!fin) return NULL;
  int N,D;
  if (fread(&N,4,1,fin)!=1 || fread(&D,4,1,fin)!=1 || N<0) {
    fclose(fin); return NULL;
  }
  printf("Number of elements removed for memory alignment: %d\n",N%32);
  N-=N%32;
  printf("Number of rows: %d\n",N);
  printf("Number of cols: %d\n",D);
  if (!valid_shape(D,N)) { fclose(fin); return NULL; }
  size_t count=size_t(D)*N;
  float* data=(float*)malloc(sizeof(float)*count);
  if (!data) { fclose(fin); return NULL; }
  bool ok=fread(data,sizeof(float),count,fin)==count;
  fclose(fin);
  for (size_t i=0;i<count;++i) if (!isfinite(data[i])) ok=false;
  if (!ok) { free(data); return NULL; }
  *ndims=D; *nevents=N;
  return data;
}
float* readCSV(char* f,int* ndims,int* nevents) {
  ifstream file(f);
  if (!file.is_open()) { cout<<"Unable to read the file "<<f<<endl; return NULL; }
  vector<string> lines;
  string line;
  while (getline(file,line)) if (!line.empty()) lines.push_back(line);
  if (lines.empty() || lines.size()>INT_MAX) return NULL;
  string header=lines[0];
  int D=0;
  char* token=strtok(&header[0],", \t");
  while (token) { ++D; token=strtok(NULL,", \t"); }
  int N=(int)lines.size()-1;
#if TRUNCATE == 1
  printf("Number of events removed to ensure memory alignment %d\n",N%32);
  N-=N%32;
#endif
  if (!valid_shape(D,N)) return NULL;
  float* data=(float*)malloc(sizeof(float)*size_t(D)*N);
  if (!data) return NULL;
  for (int i=0;i<N;++i) {
    token=strtok(&lines[i+1][0],", \t");
    for (int j=0;j<D;++j) {
      if (!token) { free(data); return NULL; }
      char* end;
      double value=strtod(token,&end);
      if (end==token || (*end && !(*end=='\r' && !end[1])) || !isfinite(value) || !isfinite((float)value)) {
        free(data); return NULL;
      }
      data[i*D+j]=(float)value;
      token=strtok(NULL,", \t");
    }
    if (token) { free(data); return NULL; }
  }
  *ndims=D; *nevents=N;
  return data;
}
float* readData(char* f,int* ndims,int* nevents) {
  size_t length=strlen(f);
  const char* ext=length>=3 ? f+length-3 : f;
  printf("File Extension: %s\n",ext);
  return strcmp(ext,"bin")==0 ? readBIN(f,ndims,nevents) : readCSV(f,ndims,nevents);
}
