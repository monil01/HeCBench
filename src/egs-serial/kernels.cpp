// Sequential execution of the original 80 blocks / 16 groups / 32 lanes.
// Lane groups are data only: no threads, vector intrinsics, or runtime API.
bool almostEqual(float a, float b) {
    int64_t ia = static_cast<int32_t>(float_bits(a));
    int64_t ib = static_cast<int32_t>(float_bits(b));
    if (ia < 0) ia = -int64_t(float_bits(a) & 0x7fffffffU);
    if (ib < 0) ib = -int64_t(float_bits(b) & 0x7fffffffU);
    return std::abs(ia - ib) <= 20; // Original geometry tolerance: MAX_ULPS.
}

struct RandomGroup {
    MT_param param;
    MT_tables_t table;
    uint status[MT_N];
    float values[WARP_SIZE * MT_NUM_PER_THREAD];
    int next;
};

// Each CUDA loop iteration reads its entire group before committing stores.
// In particular M may be smaller than 32, so an ascending in-place loop
// would change the recurrence. Preserve both original phases and their chunks.
void generate_random(RandomGroup &g) {
    const uint M = g.param.M;
    const int bound = std::min<int>(MT_N - M, WARP_SIZE * MT_NUM_PER_THREAD);
    for (int phase = 0; phase < 2; ++phase) {
        const int begin = phase ? bound : 0;
        const int end = phase ? MT_N : bound;
        for (int base = begin; base < end; base += WARP_SIZE) {
            uint updates[WARP_SIZE];
            for (int lane = 0; lane < WARP_SIZE && base + lane < end; ++lane) {
                int i = base + lane;
                uint x = (g.status[i] & g.param.mask) ^ g.status[(i+1) % MT_N];
                x ^= x << g.param.sh1;
                x ^= g.status[(i+M) % MT_N] >> g.param.sh2;
                x ^= g.table.recursion[x & 15];
                updates[lane] = x;
                if (i < WARP_SIZE * MT_NUM_PER_THREAD) {
                    uint t = g.status[(i+M-1) % MT_N];
                    t ^= t >> 16; t ^= t >> 8;
                    t = ((x >> 9) ^ g.table.tempering[t & 15]) | 1;
                    g.values[i] = bits_float(t) - 1.0F;
                }
            }
            for (int lane = 0; lane < WARP_SIZE && base + lane < end; ++lane)
                g.status[base+lane] = updates[lane];
        }
    }
}

void draw_random(RandomGroup &g, float out[WARP_SIZE]) {
    int i = g.next + 1;
    if (i >= MT_NUM_PER_THREAD) { generate_random(g); i = 0; }
    g.next = i;
    for (int lane = 0; lane < WARP_SIZE; ++lane) out[lane] = g.values[i * WARP_SIZE + lane];
}

// Fixed-draw source routines use this per-lane tape. All draws are generated
// for all 32 lanes, including inactive lanes, before running scalar bodies.
float random_tape[4][WARP_SIZE];
int tape_index[WARP_SIZE];
float get_rand(indices idx) { return random_tape[tape_index[idx.t]++][idx.t]; }
void prepare_random(RandomGroup &g, int n) {
    for (int i = 0; i < n; ++i) draw_random(g, random_tape[i]);
    for (int i = 0; i < WARP_SIZE; ++i) tape_index[i] = 0;
}

#include "transport.cpp"

void pair_production(indices, particle_t &p) {
    if (p.process) p.status = p_empty;
}
void photo(indices, particle_t &p) {
    if (p.process) p.status = p_empty;
}

void compton_group(RandomGroup &g, indices idx, particle_t p[WARP_SIZE]) {
    float ko[WARP_SIZE], broi[WARP_SIZE], bro[WARP_SIZE];
    float sinthe[WARP_SIZE]{}, costhe[WARP_SIZE]{}, br[WARP_SIZE]{};
    bool done[WARP_SIZE];
    for (int t = 0; t < WARP_SIZE; ++t) {
        if (p[t].process) { p[t].status = p_photon_step; p[t].latch += 1; }
        ko[t] = p[t].e / ELECTRON_REST_MASS_FLOAT;
        broi[t] = 1.0F + 2.0F * ko[t]; bro[t] = 1.0F / broi[t];
        done[t] = !p[t].process;
    }
    bool all_done;
    do {
        prepare_random(g, 3);
        all_done = true;
        for (int t = 0; t < WARP_SIZE; ++t) {
            float r1 = random_tape[0][t], r2 = random_tape[1][t], r3 = random_tape[2][t];
            if (!done[t]) {
                if (ko[t] > 2.0F) {
                    float broi2 = broi[t] * broi[t];
                    float alph1 = logf(broi[t]);
                    float alph2 = ko[t] * (broi[t]+1.0F) * bro[t] * bro[t];
                    if (r1 * (alph1+alph2) < alph1) br[t] = expf(alph1*r2) * bro[t];
                    else br[t] = sqrtf(r2*broi2+1.0F-r2) * bro[t];
                    costhe[t] = (1.0F-br[t]) / (ko[t]*br[t]);
                    sinthe[t] = fmax(0.0F, costhe[t]*(2.0F-costhe[t]));
                    float aux = 1.0F + br[t]*br[t];
                    if (r3*aux < aux-br[t]*sinthe[t]) done[t] = true;
                } else {
                    br[t] = bro[t] + (1.0F-bro[t])*r1;
                    costhe[t] = (1.0F-br[t]) / (ko[t]*br[t]);
                    sinthe[t] = fmax(0.0F, costhe[t]*(2.0F-costhe[t]));
                    float rejf3 = 1.0F+br[t]*br[t]-br[t]*sinthe[t];
                    if (r2*br[t]*(broi[t]+bro[t]) < rejf3) done[t] = true;
                }
            }
            all_done &= done[t];
        }
    } while (!all_done);
    prepare_random(g, 1);
    for (int t = 0; t < WARP_SIZE; ++t) {
        if (p[t].process) p[t].e *= br[t];
        idx.t = t;
        uphi21(idx, 1.0F-costhe[t], sqrtf(sinthe[t]), p[t]);
    }
}

void rayleigh_group(RandomGroup &g, indices idx, particle_t p[WARP_SIZE]) {
    ushort med[WARP_SIZE]{};
    float xmax[WARP_SIZE]{}, maxprob[WARP_SIZE]{}, xv[WARP_SIZE]{};
    float costhe[WARP_SIZE]{}, costhe2[WARP_SIZE]{};
    bool done[WARP_SIZE], inner[WARP_SIZE];
    for (int t = 0; t < WARP_SIZE; ++t) {
        done[t] = !p[t].process;
        if (p[t].process) {
            med[t] = region_data[p[t].region].med;
            p[t].status = p_photon_step; p[t].latch += (1 << 16);
            float gle = logf(p[t].e);
            int lgle = static_cast<int>(ge[med[t]].x + ge[med[t]].y * gle);
            float2 dat = pmax[med[t]*MXGE+lgle];
            maxprob[t] = dat.x + dat.y * gle;
            xmax[t] = HC_INVERSE * p[t].e;
        }
    }
    bool all_done;
    do {
        for (int t = 0; t < WARP_SIZE; ++t) inner[t] = done[t];
        bool all_inner;
        do {
            prepare_random(g, 1);
            all_inner = true;
            for (int t = 0; t < WARP_SIZE; ++t) {
                if (!inner[t]) {
                    float temp = random_tape[0][t] * maxprob[t];
                    int bin = static_cast<int>(temp * (RAYCDFSIZE-1));
                    int ib = i_array[med[t]*RAYCDFSIZE+bin]-1;
                    int next = i_array[med[t]*RAYCDFSIZE+bin+1]-1;
                    if (next > ib) {
                        do {
                            rayleigh_data_t dat = rayleigh_data[med[t]*MXRAYFF+ib+1];
                            if (temp < dat.fcum || ib >= RAYCDFSIZE-2) break;
                            ++ib;
                        } while (true);
                    }
                    rayleigh_data_t dat = rayleigh_data[med[t]*MXRAYFF+ib];
                    temp = (temp-dat.fcum)*dat.c_array;
                    xv[t] = dat.xgrid * expf(logf(1.0F+temp)*dat.b_array);
                    if (xv[t] < xmax[t]) inner[t] = true;
                }
                all_inner &= inner[t];
            }
        } while (!all_inner);
        prepare_random(g, 1);
        all_done = true;
        for (int t = 0; t < WARP_SIZE; ++t) {
            if (!done[t]) {
                xv[t] /= p[t].e;
                costhe[t] = 1.0F-TWICE_HC2*xv[t]*xv[t];
                costhe2[t] = costhe[t]*costhe[t];
                if (2.0F*random_tape[0][t] < 1.0F+costhe2[t]) done[t] = true;
            }
            all_done &= done[t];
        }
    } while (!all_done);
    prepare_random(g, 1);
    for (int t = 0; t < WARP_SIZE; ++t) {
        idx.t = t; uphi21(idx, costhe[t], sqrtf(1.0F-costhe2[t]), p[t]);
    }
}

void simulation_step_kernel(bool init, bool limit_reached) {
    const uchar order[] = {p_photon_step, p_new_particle, p_user_discard, p_compton,
                          p_photo, p_rayleigh, p_pair, p_cutoff_discard};
    for (uint b = 0; b < SIMULATION_NUM_BLOCKS; ++b) {
        for (int cat = 0; cat < NUM_DETECTOR_CAT; ++cat) {
            memset(detector_scores_count[b][cat], 0, detector.N.x*detector.N.y*sizeof(float));
            memset(detector_scores_energy[b][cat], 0, detector.N.x*detector.N.y*sizeof(float));
        }
        ulong block_counts[NUM_CAT]{};
        double block_weight = 0;
        ulong block_depth = 0, block_iterations = 0;
        for (uint w = 0; w < SIMULATION_WARPS_PER_BLOCK; ++w) {
            uint mi = b*SIMULATION_WARPS_PER_BLOCK+w;
            RandomGroup g;
            g.param = MT_params[mi]; g.table = MT_tables[mi]; g.next = 0;
            memcpy(g.status, MT_statuses+mi*MT_NUM_STATUS, sizeof(g.status));
            generate_random(g);
            particle_t *p = particles+mi*WARP_SIZE;
            if (init) for (int t = 0; t < WARP_SIZE; ++t) p[t].status = p_new_particle;
            double group_weight = 0;
            for (uint i = 0; i < simulation_iterations; ++i) {
                ++block_iterations;
                bool done[WARP_SIZE]{};
                for (int t = 0; t < WARP_SIZE; ++t)
                    if (p[t].status == p_empty && !limit_reached) p[t].status = p_new_particle;
                for (uchar step : order) {
                    int count = 0;
                    bool all_done = true;
                    for (int t = 0; t < WARP_SIZE; ++t) {
                        p[t].process = p[t].status == step;
                        done[t] |= p[t].process;
                        count += p[t].process; all_done &= done[t];
                    }
                    if (count) {
                        indices idx{b, static_cast<uchar>(w), 0, mi*WARP_SIZE};
                        if (step == p_compton) compton_group(g, idx, p);
                        else if (step == p_rayleigh) rayleigh_group(g, idx, p);
                        else {
                            if (step == p_photon_step) prepare_random(g, 3);
                            if (step == p_new_particle) prepare_random(g, 4);
                            float weights[WARP_SIZE]{};
                            for (int t = 0; t < WARP_SIZE; ++t) {
                                idx.t = t; idx.p = mi*WARP_SIZE+t;
                                switch (step) {
                                case p_photon_step: photon_step(idx, p[t]); break;
                                case p_new_particle: new_particle(idx, p[t], weights); break;
                                case p_user_discard: user_discard(idx, p[t]); break;
                                case p_photo: photo(idx, p[t]); break;
                                case p_pair: pair_production(idx, p[t]); break;
                                case p_cutoff_discard: cutoff_discard(idx, p[t]); break;
                                }
                            }
                            if (step == p_new_particle) {
                                double weight = 0;
                                for (int t = 0; t < WARP_SIZE; ++t) weight += double(weights[t]);
                                group_weight += weight;
                            }
                        }
                        block_counts[step] += count; ++block_depth;
                    }
                    if (all_done) break;
                }
                bool any_done = false;
                for (int t = 0; t < WARP_SIZE; ++t) any_done |= done[t];
                if (!any_done && limit_reached) break;
            }
            memcpy(MT_statuses+mi*MT_NUM_STATUS, g.status, sizeof(g.status));
            block_weight += group_weight;
        }
        for (int cat = 0; cat < NUM_CAT; ++cat) (*total_step_counts)[b][cat] = block_counts[cat];
        if (block_weight > 0) (*total_weights)[b] += block_weight;
        (*total_list_depth)[b] = block_depth;
        (*total_num_inner_iterations)[b] = block_iterations;
    }
}

void sum_detector_scores_kernel() {
    for (int kind = 0; kind < 2; ++kind)
        for (int cat = 0; cat < NUM_DETECTOR_CAT; ++cat)
            for (uint i = 0; i < detector.N.x * detector.N.y; ++i) {
                double total = 0;
                for (uint b = 0; b < SIMULATION_NUM_BLOCKS; ++b)
                    total += double(kind ? detector_scores_count[b][cat][i] : detector_scores_energy[b][cat][i]);
                (kind ? detector_totals_count[cat] : detector_totals_energy[cat])[i] += total;
            }
}
