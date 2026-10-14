/* Original binary schema by Kaz Yoshii kazutomo.yoshii@gmail.
 * Checked serial reader: reads are not compiled out under NDEBUG. */
#include "read_data.h"
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>

int read_data(const char *name,extend2_dat *d) {
  if(!d) return 0;
  std::memset(d,0,sizeof(*d));
  FILE *f=std::fopen(name,"rb");
  if(!f) {std::perror(name);return 0;}
  bool ok=std::fread(&d->qlen,4,1,f)==1 && d->qlen>0 && d->qlen<=1000000;
  if(ok) {d->query=(unsigned char*)std::malloc(d->qlen);ok=d->query&&std::fread(d->query,1,d->qlen,f)==size_t(d->qlen);}
  if(ok) ok=std::fread(&d->tlen,4,1,f)==1&&d->tlen>=0&&d->tlen<=1000000;
  if(ok) {d->target=(unsigned char*)std::malloc(size_t(d->tlen)+1);ok=d->target&&std::fread(d->target,1,d->tlen,f)==size_t(d->tlen);}
  if(ok) ok=std::fread(&d->m,4,1,f)==1&&d->m>0&&d->m<=5&&std::fread(d->mat,1,25,f)==25;
  int *fields[]={&d->o_del,&d->e_del,&d->o_ins,&d->e_ins,&d->w,&d->end_bonus,&d->zdrop,&d->h0,
                 &d->qle,&d->tle,&d->gtle,&d->gscore,&d->max_off,&d->score};
  for(int *p:fields) if(ok) ok=std::fread(p,4,1,f)==1;
  if(ok) ok=std::fread(&d->tsc,8,1,f)==1&&std::fread(&d->sec,8,1,f)==1&&std::fgetc(f)==EOF;
  if(std::fclose(f)!=0) ok=false;
  if(ok) {
    for(int i=0;i<d->qlen;++i) if(d->query[i]>=d->m) ok=false;
    for(int i=0;i<d->tlen;++i) if(d->target[i]>=d->m) ok=false;
    if(d->o_del<0||d->o_ins<0||d->e_del<=0||d->e_ins<=0||d->w<0||d->h0<0) ok=false;
    const long long limit=INT_MAX/4;
    if(std::abs((long long)d->end_bonus)>limit||std::abs((long long)d->zdrop)>limit||d->w>limit||
       (long long)d->o_del+(long long)d->e_del*(d->qlen+d->tlen+1)>limit||
       (long long)d->o_ins+(long long)d->e_ins*(d->qlen+d->tlen+1)>limit||
       (long long)d->h0+127LL*d->qlen+std::abs((long long)d->end_bonus)>limit) ok=false;
  }
  if(!ok) {std::fprintf(stderr,"Invalid/truncated extend2 input: %s\n",name);std::free(d->query);std::free(d->target);d->query=d->target=nullptr;return 0;}
  return 1;
}
