// Validation only: exact original CPU expressions plus independent dense math.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include "tuningParameters.h"
#include "kernels_compact_storage.h"

int source_candidate(float*,int*,int,int,char*,float*,char*,int*,float*,int,int,int,int*,float);
float *source_generate(float**,int**,int*,float,int,int);

static void read_exact(FILE *file, void *data, size_t bytes)
{
    if (fread(data,1,bytes,file)!=bytes) throw std::runtime_error("Truncated state capture");
}

static std::vector<int> candidate(bool source, int seed, int count, int n, int d,
                                  float t, std::vector<int>& indices,
                                  std::vector<float>& distances, std::vector<char>& used)
{
    std::vector<char> mask(n);
    std::vector<float> cache(d);
    std::vector<int> result(n);
    float values[64]; int points[64];
    int size;
    if (source)
        size=source_candidate(values,points,seed,0,mask.data(),distances.data(),used.data(),
                              indices.data(),cache.data(),count,n,d,result.data(),t);
    else
        size=generate_candidate_cluster_compact_storage(values,points,seed,0,mask.data(),
              distances.data(),used.data(),indices.data(),cache.data(),count,n,d,result.data(),t);
    result.resize(size);
    return result;
}

// Dense Euclidean/eligibility matrix is built independently of compact kernels.
// Infinity represents a missing strict-radius graph edge, including exact
// threshold distances excluded by the original construction.
static std::vector<int> math_candidate(int seed, int count, int n, float t,
                                       const std::vector<float>& dense,
                                       const std::vector<char>& used)
{
    std::vector<int> cluster(1,seed);
    std::vector<char> chosen(n,0);
    chosen[seed]=1;
    while ((int)cluster.size()<count) {
        float best=FLT_MAX;
        int next=-1;
        for (int p=0;p<n;++p) {
            if (chosen[p] || used[p]) continue;
            float diameter=0;
            for (int q:cluster) diameter=std::max(diameter,dense[(size_t)p*n+q]);
            if (diameter<=t && (diameter<best || (diameter==best && p<next))) {
                best=diameter; next=p;
            }
        }
        if (next<0) break;
        chosen[next]=1;
        cluster.push_back(next);
    }
    return cluster;
}

static bool full(const char *path)
{
    FILE *file=fopen(path,"rb");
    if (!file) throw std::runtime_error("Cannot open state capture");
    int header[2]; float threshold;
    read_exact(file,header,sizeof(header)); read_exact(file,&threshold,sizeof(threshold));
    const int n=header[0],d=header[1];
    if (n!=4096 || d<1 || d>=n || threshold!=1.0f)
        throw std::runtime_error("Unexpected original-standard header");
    std::vector<float> xy(2*n),distance((size_t)n*d);
    std::vector<int> index((size_t)n*d),degree(n);
    read_exact(file,xy.data(),xy.size()*sizeof(float));
    read_exact(file,index.data(),index.size()*sizeof(int));
    read_exact(file,distance.data(),distance.size()*sizeof(float));
    read_exact(file,degree.data(),degree.size()*sizeof(int));
    float *refdist,*refxy; int *refindex,refdegree;
    srandom(1); // POSIX default random() state used by the unseeded source.
    refxy=source_generate(&refdist,&refindex,&refdegree,threshold,n,0);
    bool ok=refdegree==d && !memcmp(refxy,xy.data(),xy.size()*sizeof(float)) &&
        !memcmp(refdist,distance.data(),distance.size()*sizeof(float)) &&
        !memcmp(refindex,index.data(),index.size()*sizeof(int));
    free(refxy); free(refdist); free(refindex);
    printf("source data/compact bitwise=%s N=%d D=%d\n",ok?"PASS":"FAIL",n,d);

    std::vector<float> dense((size_t)n*n,FLT_MAX);
    size_t graph_bad=0,distance_bad=0,degree_bad=0,independent_graph_bad=0;
    long double max_abs=0;
    for (int p=0;p<n;++p) {
        int position=0;
        for (int q=0;q<n;++q) {
            if (p==q) { dense[(size_t)p*n+q]=0; continue; }
            // Exact source precision/order, separate from the compact generator.
            float dx=xy[2*p]-xy[2*q],dy=xy[2*p+1]-xy[2*q+1];
            float square=dx*dx+dy*dy;
            long double ex=(long double)xy[2*p]-xy[2*q],ey=(long double)xy[2*p+1]-xy[2*q+1];
            long double exact=std::sqrt(ex*ex+ey*ey);
            const bool edge=square<threshold*threshold;
            independent_graph_bad+=edge!=(exact<(long double)threshold);
            if (!edge) continue;
            const float value=(float)std::sqrt((double)square);
            dense[(size_t)p*n+q]=value;
            if (position>=d) { ++graph_bad; continue; }
            const size_t off=(size_t)p*d+position++;
            graph_bad+=index[off]!=q;
            distance_bad+=memcmp(&distance[off],&value,sizeof(float))!=0;
            const long double error=std::fabs((long double)distance[off]-exact);
            max_abs=std::max(max_abs,error);
            distance_bad+=error>1e-6L;
        }
        degree_bad+=degree[p]!=position;
        for (;position<d;++position) {
            graph_bad+=index[(size_t)p*d+position]!=-1;
            distance_bad+=distance[(size_t)p*d+position]!=FLT_MAX;
        }
    }
    ok &= !graph_bad && !distance_bad && !degree_bad && !independent_graph_bad;
    printf("all_pairs=%zu graph_bad=%zu distance_bad=%zu degree_bad=%zu independent_graph_bad=%zu max_abs=%.9Lg\n",
           (size_t)n*n,graph_bad,distance_bad,degree_bad,independent_graph_bad,max_abs);

    std::vector<int> remaining(n);
    for (int i=0;i<n;++i) remaining[i]=i;
    std::vector<char> used(n,0);
    size_t evaluated=0,source_bad=0,math_bad=0,partition_bad=0,seed_bad=0,maximal_bad=0;
    int stages=0,last_card=0;
    while (!remaining.empty()) {
        int stage[2];
        if (fread(stage,sizeof(int),2,file)!=2) { ok=false; break; }
        ++stages;
        const int count=remaining.size(),teams=std::min(576,count);
        if (stage[0]!=count || stage[1]!=teams) throw std::runtime_error("Invalid stage shape");
        std::vector<int> cards(2*teams);
        read_exact(file,cards.data(),cards.size()*sizeof(int));
        int best=-1,seed=-1;
        for (int team=0;team<teams;++team) {
            int local_best=-1,local_seed=-1;
            for (int i=team;i<count;i+=teams) {
                const int p=remaining[i];
                if (degree[p]<=local_best) continue; // Preserve source pruning.
                const std::vector<int> cluster=candidate(true,p,count,n,d,threshold,index,distance,used);
                ++evaluated;
                if ((int)cluster.size()>local_best) {
                    local_best=cluster.size();local_seed=p;
                }
            }
            source_bad+=cards[2*team]!=local_best || cards[2*team+1]!=local_seed;
            if (local_best>best) { best=local_best;seed=local_seed; }
        }
        int selected[2];read_exact(file,selected,sizeof(selected));
        seed_bad+=selected[0]!=seed || selected[1]!=best;
        if (selected[1]<1 || selected[1]>count) throw std::runtime_error("Invalid cluster size");
        std::vector<int> actual(selected[1]);
        read_exact(file,actual.data(),actual.size()*sizeof(int));
        const std::vector<int> source=candidate(true,seed,count,n,d,threshold,index,distance,used);
        const std::vector<int> math=math_candidate(seed,count,n,threshold,dense,used);
        source_bad+=actual!=source;
        math_bad+=actual!=math;
        std::vector<char> membership(n,0);
        for (int p:actual) {
            if (p<0 || p>=n || used[p] || membership[p]) { ++partition_bad; continue; }
            membership[p]=1;
        }
        // Independent diameter, eligibility, and inclusion-maximality checks.
        for (int p:actual) for (int q:actual)
            math_bad+=dense[(size_t)p*n+q]>threshold;
        if ((int)actual.size()<count)
            for (int p:remaining) {
                if (membership[p]) continue;
                bool eligible=true;
                for (int q:actual) eligible &= dense[(size_t)p*n+q]<=threshold;
                maximal_bad+=eligible;
            }
        std::vector<int> next;
        for (int p:remaining) if (!membership[p]) next.push_back(p);
        for (int p:actual) used[p]=1;
        std::vector<int> captured_remaining(count-selected[1]);
        std::vector<char> captured_mask(n);
        read_exact(file,captured_remaining.data(),captured_remaining.size()*sizeof(int));
        read_exact(file,captured_mask.data(),n);
        partition_bad+=next!=captured_remaining || used!=captured_mask;
        remaining.swap(next);
        last_card=selected[1];
        if (last_card<=1) break;
    }
    ok &= fgetc(file)==EOF;
    fclose(file);
    if (last_card==1) {
        // Source intentionally leaves isolated singleton residue unassigned.
        for (int p:remaining) for (int q:remaining)
            if (p!=q && dense[(size_t)p*n+q]<=threshold) ++maximal_bad;
    }
    ok &= !source_bad && !math_bad && !partition_bad && !seed_bad && !maximal_bad;
    printf("stages=%d evaluated_source_candidates=%zu remaining=%zu source_bad=%zu math_bad=%zu partition_bad=%zu seed_bad=%zu maximal_bad=%zu\n",
           stages,evaluated,remaining.size(),source_bad,math_bad,partition_bad,seed_bad,maximal_bad);
    return ok;
}

static bool fixtures()
{
    bool ok=true;
    for (int test=0;test<5;++test) {
        const int n=test==4?802:7;
        const float t=1;
        std::vector<float> xy(2*n,0),dense((size_t)n*n,FLT_MAX);
        for (int p=0;p<n;++p) {
            if (test==0) xy[2*p]=p*0.25f; // chain: diameter, not connectivity
            if (test==1) xy[2*p]=p;       // strict threshold excludes equality
            if (test==2) { xy[2*p]=(p%3)*0.25f;xy[2*p+1]=(p/3)*0.25f; }
            if (test==3) xy[2*p]=(p%2 ? -1 : 1)*0.25f; // duplicate/equidistant
        }
        std::vector<int> degree(n,0);
        int d=0;
        for (int p=0;p<n;++p) for (int q=0;q<n;++q) {
            if (p==q) { dense[(size_t)p*n+q]=0;continue; }
            const double dx=(double)xy[2*p]-xy[2*q],dy=(double)xy[2*p+1]-xy[2*q+1];
            if (dx*dx+dy*dy<1) {
                dense[(size_t)p*n+q]=(float)std::sqrt(dx*dx+dy*dy);
                ++degree[p]; d=std::max(d,degree[p]);
            }
        }
        d=std::max(d,1); // empty graph needs addressable sentinel storage
        std::vector<int> index((size_t)n*d,-1);
        std::vector<float> dist((size_t)n*d,FLT_MAX);
        for (int p=0;p<n;++p) {
            int k=0;
            for (int q=0;q<n;++q)
                if (p!=q && dense[(size_t)p*n+q]!=FLT_MAX) {
                    index[(size_t)p*d+k]=q;dist[(size_t)p*d+k++]=dense[(size_t)p*n+q];
                }
        }
        std::vector<char> used(n,0);
        if (test==4) for (int p=1;p<n-2;++p) used[p]=1;
        const int count=test==4?3:n;
        for (int seed=0;seed<(test==4?1:n);++seed) {
            const auto actual=candidate(false,seed,count,n,d,t,index,dist,used);
            const auto source=candidate(true,seed,count,n,d,t,index,dist,used);
            const auto math=math_candidate(seed,count,n,t,dense,used);
            ok &= actual==source && actual==math;
            if (test==0 && seed==0) ok &= actual==std::vector<int>({0,1,2,3});
            if (test==1) ok &= actual==std::vector<int>({seed});
            if (test==3 && seed==0) ok &= actual==std::vector<int>({0,2,4,6,1,3,5});
            if (test==4) ok &= actual==std::vector<int>({0,800,801});
        }
        printf("fixture=%d N=%d D=%d status=%s\n",test,n,d,ok?"PASS":"FAIL");
    }
    return ok;
}

int main(int argc,char **argv)
{
    try {
        const bool ok=argc==2?full(argv[1]):fixtures();
        puts(ok?"accuracy PASS":"accuracy FAIL");
        return ok?0:1;
    } catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what());return 1; }
}
