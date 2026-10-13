// Independent mathematical checks: no rerun of a transport algorithm as oracle.
#define main egs_benchmark_main
#include "main.cpp"
#undef main
#include <vector>
#include <limits>

static size_t checks = 0;
static void require(bool good, const char *label) {
    ++checks;
    if (!good) { fprintf(stderr, "FAIL: %s (check %zu)\n", label, checks); exit(1); }
}
static void near(double actual, double expected, const char *label) {
    require(std::isfinite(actual) && std::isfinite(expected) &&
        fabs(actual-expected) <= 1e-3 * std::max(1.0, fabs(expected)), label);
}

// Independent direct Klein-Nishina angular quadrature, rather than the source
// analytic antiderivative. Constants match the source single-precision inputs.
static double kn_integral(double e) {
    const int n = 20000;
    double total = 0, k = e / double(ELECTRON_REST_MASS_FLOAT);
    for (int i = 0; i <= n; ++i) {
        double c = -1.0 + 2.0*i/n;
        double r = 1.0/(1.0+k*(1.0-c));
        double f = r*r*(r+1.0/r-(1.0-c*c));
        total += (i == 0 || i == n ? 1 : i % 2 ? 4 : 2)*f;
    }
    return double(0.1274783851F)/double(ELECTRON_REST_MASS_FLOAT)*total*2.0/(3.0*n);
}

// Geometry oracle intersects a ray with the voxel's six face planes and then
// classifies a point just beyond the first face. No calls to isWhere/howfar.
static int linear_cell(float x, const float *bounds, uint n) {
    for (uint i = 0; i < n; ++i) if (x >= bounds[i] && x < bounds[i+1]) return i;
    return -1;
}
static uint classify(double x, double y, double z) {
    int ix = linear_cell(x, phantom.x_bounds, phantom.N.x);
    int iy = linear_cell(y, phantom.y_bounds, phantom.N.y);
    int iz = linear_cell(z, phantom.z_bounds, phantom.N.z);
    if (ix < 0 || iy < 0 || iz < 0) return 0;
    return 1+ix+iy*phantom.N.x+iz*phantom.N.x*phantom.N.y;
}

// Independent GF(2) evaluator: express the recurrence as individual bit
// equations from the input parameter coefficients. This does not use the
// production lookup tables, its shift/XOR recurrence, or its float converter.
static uint polynomial_word(uint a, uint b, uint c, const MT_input_param &p) {
    unsigned bits[32]{};
    for (unsigned bit=0;bit<32;++bit) {
        bits[bit] = ((a>>bit)&1U) * ((p.mask>>bit)&1U) ^ ((b>>bit)&1U);
    }
    unsigned expanded[32]{};
    for (unsigned bit=0;bit<32;++bit) {
        expanded[bit] = bits[bit] ^ (bit>=p.sh1 ? bits[bit-p.sh1] : 0)
            ^ (bit+p.sh2<32 ? (c>>(bit+p.sh2))&1U : 0);
    }
    uint result=0;
    for (unsigned bit=0;bit<32;++bit) {
        unsigned value=expanded[bit];
        for(unsigned j=0;j<4;++j) value ^= expanded[j] * ((p.tbl[j]>>bit)&1U);
        result |= value<<bit;
    }
    return result;
}

static void check_rng() {
    FILE *f=fopen(MT_params_file,"rb");
    require(f!=nullptr,"RNG original parameter file");
    // Read each original parameter record, independent of init_MTs output.
    for (uint stream=0;stream<SIMULATION_NUM_BLOCKS*SIMULATION_WARPS_PER_BLOCK;++stream) {
        MT_input_param param{};
        require(fread(&param,sizeof(param),1,f)==1,"RNG parameter record");
        require(param.mexp==MT_EXP && param.bit_size==32,"RNG parameter format");
        RandomGroup actual{}; actual.param=MT_params[stream]; actual.table=MT_tables[stream];
        memcpy(actual.status,MT_statuses+stream*MT_NUM_STATUS,sizeof(actual.status));
        uint expected[MT_N]; memcpy(expected,actual.status,sizeof(expected));
        // Independent mathematical seeding check, including wrapping arithmetic.
        uint hidden=param.tbl[2] ^ (param.tbl[3]<<16);
        uint tmp=hidden; tmp+=tmp>>16; tmp+=tmp>>8;
        uint fill=(tmp&255U)*0x01010101U;
        uint prev=1325631759;
        require(expected[0]==prev,"RNG seed");
        for(uint i=1;i<MT_N;++i) {
            uint base=i==1 ? hidden : fill;
            uint seeded=base ^ uint(uint64_t(1812433253U)*(prev^(prev>>30))+i);
            require(expected[i]==seeded,"RNG seeded status"); prev=seeded;
        }
        float expected_values[WARP_SIZE*MT_NUM_PER_THREAD]{};
        int split=std::min<int>(MT_N-param.M,WARP_SIZE*MT_NUM_PER_THREAD);
        for(int phase=0;phase<2;++phase) {
            int first=phase ? split : 0, last=phase ? MT_N : split;
            for(int chunk=first;chunk<last;chunk+=WARP_SIZE) {
                uint before[MT_N]; memcpy(before,expected,sizeof(before));
                for(int i=chunk;i<std::min(chunk+WARP_SIZE,last);++i) {
                    uint result=polynomial_word(before[i],before[(i+1)%MT_N],before[(i+param.M)%MT_N],param);
                    expected[i]=result;
                    if(i<WARP_SIZE*MT_NUM_PER_THREAD) {
                        uint t=before[(i+param.M-1)%MT_N];
                        // Tempering index by bit parity, without shift/XOR folding.
                        uint index=0;
                        for(unsigned j=0;j<4;++j) {
                            unsigned parity=0;
                            for(unsigned bit=j;bit<32;bit+=8) parity ^= (t>>bit)&1U;
                            index |= parity<<j;
                        }
                        uint coefficient=0;
                        for(unsigned j=0;j<4;++j) if((index>>j)&1U) coefficient ^= param.tmp_tbl[j];
                        uint mantissa=((result>>9)^(coefficient>>9)) | 1U;
                        // The constructed IEEE float minus 1 equals mantissa/2^23.
                        expected_values[i]=double(mantissa)/8388608.0;
                    }
                }
            }
        }
        generate_random(actual);
        for(int i=0;i<MT_N;++i) require(actual.status[i]==expected[i],"RNG bit polynomial status");
        for(int i=0;i<WARP_SIZE*MT_NUM_PER_THREAD;++i)
            require(actual.values[i]==expected_values[i],"RNG exact float mantissa");
    }
    fclose(f);
}

int main() {
    init(1325631759);
    check_rng();
    indices idx{0,0,0,0};
    // Supplied histogram probability masses vs the completed alias table.
    std::ifstream f(spec_file);
    std::string title; std::getline(f, title);
    int n, mode; double low; f >> n >> low >> mode;
    std::vector<double> mass(n), alias(n, 0.0);
    double sum = 0;
    require(mode == 0 && uint(n) == source.n, "source histogram dimensions");
    for (int i = 0; i < n; ++i) {
        double edge; f >> edge >> mass[i]; sum += mass[i];
        near(source.xi[i+1], edge, "spectrum endpoints");
    }
    for (int j = 0; j < n; ++j) {
        require(source.wi[j] >= 0 && source.wi[j] <= 1, "alias probability bounds");
        require(source.bin[j] >= 0 && source.bin[j] < n, "alias index bounds");
        alias[j] += double(source.wi[j])/n;
        alias[source.bin[j]] += (1.0-double(source.wi[j]))/n;
    }
    for (int i = 0; i < n; ++i) near(alias[i], mass[i]/sum, "alias mass vs input spectrum");
    // Validate source direction/weight by direct point-to-point geometry.
    for (int t = 0; t < WARP_SIZE; ++t) {
        idx.t = t; tape_index[t] = 0;
        float r1 = (t+0.25F)/WARP_SIZE, r2 = (31-t+0.75F)/WARP_SIZE;
        random_tape[0][t] = r1; random_tape[1][t] = r2;
        random_tape[2][t] = (t+0.5F)/WARP_SIZE; random_tape[3][t] = .25F;
        particle_t p{}; p.process = true;
        float weights[WARP_SIZE]{}; new_particle(idx, p, weights);
        double dx = source.rectangle_min.x+source.rectangle_size.x*r1-source.source_point.x;
        double dy = source.rectangle_min.y+source.rectangle_size.y*r2-source.source_point.y;
        double dz = source.rectangle_z-source.source_point.z;
        double length = sqrt(dx*dx+dy*dy+dz*dz);
        near(p.u, dx/length, "source u"); near(p.v, dy/length, "source v");
        near(p.w, dz/length, "source w");
        near(p.wt, source.rectangle_area*fabs(dz)/(length*length*length), "source solid angle weight");
        require(p.e >= source.xi[0] && p.e <= source.xi[n], "source sampled energy bounds");
        require(p.latch == 0 && p.region == 0 && p.status == p_photon_step, "new particle state");
    }
    idx.t = 0;
    for (int j = 0; j < 1500; ++j) {
        uint ix = (j*7)%phantom.N.x, iy = (j*11)%phantom.N.y, iz = (j*13)%phantom.N.z;
        particle_t p{};
        p.x = .5F*(phantom.x_bounds[ix]+phantom.x_bounds[ix+1]);
        p.y = .5F*(phantom.y_bounds[iy]+phantom.y_bounds[iy+1]);
        p.z = .5F*(phantom.z_bounds[iz]+phantom.z_bounds[iz+1]);
        p.u = j%2 ? .7F : -.7F; p.v = j%3 ? .23F : -.23F; p.w = j%5 ? .61F : -.61F;
        p.region = 1+ix+iy*phantom.N.x+iz*phantom.N.x*phantom.N.y;
        double faces[] = {
            ((p.u>0 ? phantom.x_bounds[ix+1] : phantom.x_bounds[ix])-p.x)/p.u,
            ((p.v>0 ? phantom.y_bounds[iy+1] : phantom.y_bounds[iy])-p.y)/p.v,
            ((p.w>0 ? phantom.z_bounds[iz+1] : phantom.z_bounds[iz])-p.z)/p.w};
        double expected = *std::min_element(faces, faces+3);
        float distance = 100;
        uint region = howfar(idx, p, distance);
        near(distance, expected, "voxel face distance");
        require(region == classify(p.x+(expected+1e-4)*p.u, p.y+(expected+1e-4)*p.v,
            p.z+(expected+1e-4)*p.w), "voxel face region");
    }
    for (int axis = 0; axis < 3; ++axis) for (int sign : {-1,1}) {
        particle_t p{};
        float pos[3]{.123F,.157F,.193F}, dir[3]{0,0,0};
        pos[axis] = 30*sign; dir[axis] = -sign;
        p.x=pos[0]; p.y=pos[1]; p.z=pos[2]; p.u=dir[0]; p.v=dir[1]; p.w=dir[2];
        const float *bounds[] = {phantom.x_bounds,phantom.y_bounds,phantom.z_bounds};
        uint ns[] = {phantom.N.x,phantom.N.y,phantom.N.z};
        double distance_expected = fabs(pos[axis]-(sign>0 ? bounds[axis][ns[axis]] : bounds[axis][0]));
        float distance=100; uint region = howfar(idx,p,distance);
        near(distance,distance_expected,"ray box entrance distance");
        require(region == classify(p.x+(distance_expected+1e-4)*p.u,
            p.y+(distance_expected+1e-4)*p.v,p.z+(distance_expected+1e-4)*p.w),"ray box entrance region");
    }
    for (double e : {0.001,0.004,0.008,0.03,0.08,0.511,1.2,5.0})
        near(kn_sigma0(e), kn_integral(e), "Klein Nishina angular integral");

    // Check sampled Compton states against energy-momentum conservation and
    // direction normalization, including both source sampling branches.
    for (int group = 0; group < 80; ++group) {
        RandomGroup g{}; g.param = MT_params[group]; g.table = MT_tables[group];
        memcpy(g.status, MT_statuses+group*MT_NUM_STATUS,sizeof(g.status));
        generate_random(g);
        particle_t p[WARP_SIZE]{};
        double before[WARP_SIZE];
        for (int t = 0; t < WARP_SIZE; ++t) {
            p[t].e = group%2 ? .08F : 2.5F;
            before[t] = p[t].e; p[t].w=1; p[t].process=t%5 != 0;
        }
        compton_group(g,idx,p);
        for (int t = 0; t < WARP_SIZE; ++t) {
            if (p[t].process) {
                near(p[t].e, before[t]/(1+before[t]/double(ELECTRON_REST_MASS_FLOAT)*(1-p[t].w)),
                    "Compton energy momentum identity");
                near(p[t].u*p[t].u+p[t].v*p[t].v+p[t].w*p[t].w,1,"Compton unit direction");
                require(p[t].latch==1 && p[t].status==p_photon_step,"Compton latch/status");
            } else require(p[t].e==before[t] && p[t].w==1 && p[t].latch==0,"inactive Compton unchanged");
        }
    }
    for (int group = 0; group < 80; ++group) {
        RandomGroup g{}; g.param = MT_params[group]; g.table = MT_tables[group];
        memcpy(g.status, MT_statuses+group*MT_NUM_STATUS,sizeof(g.status));
        generate_random(g);
        particle_t p[WARP_SIZE]{};
        for (int t = 0; t < WARP_SIZE; ++t) {
            p[t].e=.08F; p[t].w=1; p[t].region=1; p[t].process=t%5!=0;
        }
        rayleigh_group(g,idx,p);
        for (int t=0; t<WARP_SIZE; ++t) {
            near(p[t].e,.08F,"Rayleigh elastic energy");
            near(p[t].u*p[t].u+p[t].v*p[t].v+p[t].w*p[t].w,1,"Rayleigh unit direction");
            require(p[t].latch==(p[t].process ? 65536U : 0U),"Rayleigh latch");
        }
    }
    // Detector category and exact pixel splitting checks, no duplicate scoring oracle.
    for (int cat=0; cat<NUM_DETECTOR_CAT; ++cat) for (int split=0;split<4;++split) {
        memset(detector_scores_count[0][cat],0,detector.N.x*detector.N.y*sizeof(float));
        memset(detector_scores_energy[0][cat],0,detector.N.x*detector.N.y*sizeof(float));
        particle_t p{}; p.process=true; p.status=p_user_discard; p.w=1;
        p.z=detector.center.z; p.wt=.25F; p.e=.08F;
        p.x=((split&1) ? 0 : .25F)*detector.d.x;
        p.y=((split&2) ? 0 : .25F)*detector.d.y;
        p.latch=cat==1 ? 1 : cat==2 ? 65536 : cat==3 ? 2 : 0;
        user_discard(idx,p);
        double count=0,energy=0; int pixels=0;
        for (uint i=0;i<detector.N.x*detector.N.y;++i) {
            count+=detector_scores_count[0][cat][i]; energy+=detector_scores_energy[0][cat][i];
            if(detector_scores_count[0][cat][i]) ++pixels;
        }
        near(count,.25,"detector count conservation"); near(energy,.02,"detector energy conservation");
        require(pixels==(split==3 ? 4 : split ? 2 : 1),"pixel boundary splitting");
        require(p.status==p_empty,"user discard terminal state");
    }
    for (int process=0;process<2;++process) {
        particle_t p{}; p.process=process; p.status=p_cutoff_discard; cutoff_discard(idx,p);
        require(p.status==(process ? p_empty : p_cutoff_discard),"cutoff discard");
        p.status=p_pair; pair_production(idx,p);
        require(p.status==(process ? p_empty : p_pair),"pair absorption");
        p.status=p_photo; photo(idx,p);
        require(p.status==(process ? p_empty : p_photo),"photo absorption");
    }
    // A vacuum ray misses the phantom and reaches the detector stage.
    particle_t p{}; p.process=true; p.status=p_photon_step; p.x=100; p.z=-30;
    p.w=1; p.wt=1; p.e=.08F;
    for(int t=0;t<WARP_SIZE;++t) tape_index[t]=0;
    random_tape[0][0]=.5F; random_tape[1][0]=.4F; random_tape[2][0]=.3F;
    photon_step(idx,p);
    require(p.status==p_user_discard && p.region==0,"vacuum photon transport");
    // Arbitrary per-block scores have a known arithmetic-series reduction.
    for(uint b=0;b<SIMULATION_NUM_BLOCKS;++b)
        for(int cat=0;cat<NUM_DETECTOR_CAT;++cat) {
            detector_scores_count[b][cat][0]=float(b+1)*(cat+1);
            detector_scores_energy[b][cat][0]=float(b+1)*(cat+1)*.125F;
        }
    sum_detector_scores_kernel();
    for(int cat=0;cat<NUM_DETECTOR_CAT;++cat) {
        double expected=double(SIMULATION_NUM_BLOCKS)*(SIMULATION_NUM_BLOCKS+1)/2*(cat+1);
        near(detector_totals_count[cat][0],expected,"block score count reduction");
        near(detector_totals_energy[cat][0],expected*.125,"block score energy reduction");
    }
    free_all();
    printf("PASS: %zu independent source/math checks; tolerance 1e-3*max(1,abs(expected)), geometry 20 ULP\n",checks);
}
