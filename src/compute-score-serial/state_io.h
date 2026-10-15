#ifndef COMPUTE_SCORE_STATE_IO_H
#define COMPUTE_SCORE_STATE_IO_H
// Actual arrays after original timing and source CPU verification, never input
// to production kernels. All generated input and both output stages retained.
static int write_score_state(const uint *high,const uint *low) {
  const char *path=getenv("SCORE_STATE_FILE");if(!path)return 0;
  FILE *f=fopen(path,"wb");if(!f){perror(path);return 1;}
  const char magic[8]={'C','S','C','O','R','E','1',0};
  uint h[6]={total_num_docs,total_doc_size,total_doc_size_no_padding,repeat,m_z,m_w};
  bool bad=fwrite(magic,8,1,f)!=1||fwrite(h,sizeof(h),1,f)!=1;
#define SCORE_WRITE(ptr,count) do { if(fwrite((ptr),sizeof(*(ptr)),(count),f)!=(size_t)(count))bad=true; } while(0)
  SCORE_WRITE(h_docSizes.get(),total_num_docs);
  SCORE_WRITE(h_startingDocID.get(),total_num_docs);
  SCORE_WRITE(h_numItemsPerThread.get(),total_num_docs);
  SCORE_WRITE(h_docInfo.get(),total_num_docs);
  SCORE_WRITE(h_profileScore.get(),total_num_docs);
  SCORE_WRITE(high,total_doc_size/128);
  SCORE_WRITE(low,total_doc_size/128);
  SCORE_WRITE(h_isWordInProfileHash.get(),16384);
  SCORE_WRITE(h_profileWeights.get(),16777216);
  SCORE_WRITE(h_docWordFrequencies_dimm1.get(),total_doc_size/2);
  SCORE_WRITE(h_docWordFrequencies_dimm2.get(),total_doc_size/2);
#undef SCORE_WRITE
  if(fclose(f))bad=true;
  if(bad)fprintf(stderr,"ERROR: score state write failed\n");
  return bad;
}
#endif
