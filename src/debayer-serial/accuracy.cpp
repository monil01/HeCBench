// Independent integer convolution-matrix oracle, separate from timed code.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <vector>
#include "util.h"
#include "image.h"
#include "kernel.h"

void source_cpu(unsigned, unsigned, const uchar *, unsigned, uchar *, unsigned, int);

// Numerators on a 5x5 neighborhood: cross /8, horizontal /16,
// vertical /16, opposite-color checker /16.
static const int weights[4][25] = {
    {0,0,-1,0,0, 0,0,2,0,0, -1,2,4,2,-1, 0,0,2,0,0, 0,0,-1,0,0},
    {0,0,1,0,0, 0,-2,0,-2,0, -2,8,10,8,-2, 0,-2,0,-2,0, 0,0,1,0,0},
    {0,0,-2,0,0, 0,-2,8,-2,0, 1,0,10,0,1, 0,-2,8,-2,0, 0,0,-2,0,0},
    {0,0,-3,0,0, 0,4,0,4,0, -3,0,12,0,-3, 0,4,0,4,0, 0,0,-3,0,0}
};

static int reflect(int p, int extent)
{
    const int period = 2 * (extent - 1);
    p %= period;
    if (p < 0) p += period;
    return p < extent ? p : period - p;
}

static uchar filter(const uchar *in, int pitch, int w, int h, int x, int y, int which)
{
    long numerator = 0;
    for (int dy=-2; dy<=2; ++dy)
        for (int dx=-2; dx<=2; ++dx) {
            const int coefficient = weights[which][(dy+2)*5+dx+2];
            if (coefficient)
                numerator += coefficient * in[(size_t)reflect(y+dy,h)*pitch+reflect(x+dx,w)];
        }
    // C++ signed integer division truncates toward zero, before saturation.
    long value = numerator / (which == 0 ? 8 : 16);
    return value < 0 ? 0 : value > 255 ? 255 : value;
}

static void oracle_pixel(const uchar *in, int pitch, int w, int h, int x, int y,
                          int pattern, uchar *expected)
{
    // Coordinate table deliberately independent of the source Boolean masks.
    static const int red_x[4]={0,1,0,1}, red_y[4]={0,0,1,1};
    const bool redrow = y%2 == red_y[pattern];
    const bool redcol = x%2 == red_x[pattern];
    const int native = in[(size_t)y*pitch+x];
    if (redrow && redcol) {
        expected[0]=native;
        expected[1]=filter(in,pitch,w,h,x,y,0);
        expected[2]=filter(in,pitch,w,h,x,y,3);
    } else if (!redrow && !redcol) {
        expected[0]=filter(in,pitch,w,h,x,y,3);
        expected[1]=filter(in,pitch,w,h,x,y,0);
        expected[2]=native;
    } else {
        expected[0]=filter(in,pitch,w,h,x,y,redrow ? 1 : 2);
        expected[1]=native;
        expected[2]=filter(in,pitch,w,h,x,y,redrow ? 2 : 1);
    }
#if OUTPUT_CHANNELS == 4
    expected[3]=ALPHA_VALUE;
#else
    expected[3]=0;
#endif
}

static bool check(int w, int h, int pattern, int fixture, bool padded, const char *capture)
{
    const int ipitch=w+(padded ? 7 : 0), opitch=4*(w+(padded ? 5 : 0));
    std::vector<uchar> in((size_t)ipitch*h, 173);
    std::vector<uchar> actual((size_t)opitch*h+32, 0);
    std::vector<uchar> source(actual.size(), 0);
    // Per-channel constants provide a known asymmetric Bayer image.
    static const int color[4][4] = {{0,1,1,2},{1,0,2,1},{1,2,0,1},{2,1,1,0}};
    const int rgb[3]={29,103,211};
    srand(123);
    for (int y=0;y<h;++y)
        for (int x=0;x<w;++x) {
            int value=rand()%256;
            if (fixture==1) value=87;
            if (fixture==2) value=rgb[color[pattern][2*(y%2)+x%2]];
            if (fixture==3) value=(x==0 || y==0 || x==w-1 || y==h-1) ? 255 : 0;
            if (fixture==4) value=(x*19+y*37+x*y*3)%256;
            in[(size_t)y*ipitch+x]=value;
        }
    for (int y=0;y<h;++y)
        for (int x=4*w;x<opitch;++x)
            actual[(size_t)y*opitch+x]=source[(size_t)y*opitch+x]=173;
    for (size_t i=(size_t)opitch*h;i<actual.size();++i) actual[i]=source[i]=173;
    if (capture) {
        FILE *file=fopen(capture,"rb");
        if (!file) return false;
        const bool read_ok=fread(actual.data(),1,(size_t)opitch*h,file)==(size_t)opitch*h;
        const bool exact_size=fgetc(file)==EOF;
        fclose(file);
        if (!read_ok || !exact_size) return false;
    } else {
        malvar_he_cutler_demosaic((w+31)/32,(h+4)/5,h,w,in.data(),ipitch,
                                  actual.data(),opitch,pattern);
    }
    source_cpu(h,w,in.data(),ipitch,source.data(),opitch,pattern);
    size_t source_bad=0, oracle_bad=0, known_bad=0;
    for (size_t i=0;i<actual.size();++i) source_bad+=actual[i]!=source[i];
    long checksum=0;
    for (int y=0;y<h;++y)
        for (int x=0;x<w;++x) {
            uchar expected[4];
            oracle_pixel(in.data(),ipitch,w,h,x,y,pattern,expected);
            for (int channel=0;channel<4;++channel) {
                const uchar got=actual[(size_t)y*opitch+4*x+channel];
                oracle_bad+=got!=expected[channel];
                if (channel<3 && fixture==1) known_bad+=got!=87;
                if (channel<3 && fixture==2) known_bad+=got!=rgb[channel];
            }
        }
    // Preserve and independently reproduce the source's prefix-byte checksum.
    for (size_t i=0;i<(size_t)w*h;++i) checksum+=actual[i];
    printf("%dx%d pattern=%d fixture=%d padded=%d capture=%d bytes=%zu source_bad=%zu stencil_bad=%zu known_bad=%zu checksum=%ld\n",
           w,h,pattern,fixture,padded,capture!=nullptr,(size_t)w*h*4,
           source_bad,oracle_bad,known_bad,checksum);
    return !source_bad && !oracle_bad && !known_bad;
}

int main(int argc, char **argv)
{
    bool ok=true;
    if (argc==2) ok=check(8192,8192,RGGB,0,false,argv[1]);
    else {
        const int sizes[4][2]={{3,3},{18,7},{33,11},{65,17}};
        for (int pattern=0;pattern<4;++pattern)
            for (int fixture=0;fixture<5;++fixture)
                for (const auto &size:sizes)
                    ok &= check(size[0],size[1],pattern,fixture,true,nullptr);
    }
    puts(ok ? "accuracy PASS" : "accuracy FAIL");
    return ok ? 0 : 1;
}
