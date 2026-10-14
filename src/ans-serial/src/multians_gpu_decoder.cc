/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#include "cuhd_gpu_decoder.h"
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <limits>

//#include <thrust/device_ptr.h>
//#include <thrust/scan.h>

inline void decode_subsequence(
    std::uint32_t subsequence_size,
    std::uint32_t current_subsequence,
    std::uint32_t subsequences_processed,
    UNIT_TYPE mask,
    std::uint32_t shift,
    std::uint32_t start_bit,
    std::uint32_t &in_pos,
    UNIT_TYPE* in_ptr,
    UNIT_TYPE &window,
    UNIT_TYPE &next,
    STATE_TYPE &state,
    std::uint32_t &last_word_unit,
    std::uint32_t &last_word_bit,
    std::uint32_t &num_symbols,
    std::uint32_t &out_pos,
    SYMBOL_TYPE* out_ptr,
    std::uint32_t &next_out_pos,
    const uint* __restrict__ table,
    const std::uint32_t bits_in_unit,
    const std::uint32_t number_of_states,
    std::uint32_t &last_at,
    STATE_TYPE &last_state,
    bool overflow,
    bool write_output) {

      // current unit in this subsequence
      std::uint32_t current_unit = 0;

      // current bit position in unit
      std::uint32_t at = start_bit;

      // number of symbols found in this subsequence
      std::uint32_t num_symbols_l = 0;

      UNIT_TYPE copy_next = next;

      auto load_next = [&]() {
        window = in_ptr[in_pos];
        next = in_ptr[in_pos + 1];
        copy_next = next;
      };

      // shift to start
      if(current_subsequence == 0 || subsequences_processed == 0) {

        copy_next = at == 0 ? 0 : copy_next << (bits_in_unit - at);

        next = at == bits_in_unit ? 0 : next >> at;
        window = at == bits_in_unit ? 0 : window >> at;
        window |= copy_next;
      }

      // perform overflow from previous subsequence
      if(overflow && current_subsequence > 0 && subsequences_processed == 0) {

        // decode first symbol
        const uint hit_p = table[state - number_of_states];
        const STATE_TYPE next_state_p = (std::uint16_t) (hit_p & 0x0000FFFF);
        std::uint32_t taken = hit_p >> 24;

        state = (next_state_p << taken) | (~(mask << taken) & window);

        while(state < number_of_states) {
          std::uint32_t shift_w = window >> taken;
          ++taken;
          state = (state << 1) | (~(mask << 1) & shift_w);
        }

        if(at == 0) {
          ++num_symbols_l;

          if(write_output) {
            if(out_pos < next_out_pos) {
              out_ptr[out_pos] = (hit_p & ((std::uint32_t) 0x00FF0000)) >> 16;
              ++out_pos;
            }
          }
        }

        if(taken > 0) {
          copy_next = next;
          copy_next <<= bits_in_unit - taken;
        }

        else copy_next = 0;

        next >>= taken;
        window >>= taken;
        at += taken;
        window |= copy_next;

        // overflow
        if(at > bits_in_unit) {
          ++in_pos;
          load_next();
          at -= bits_in_unit;
          window = at == bits_in_unit ? 0 : window >> at;
          next = at == bits_in_unit ? 0 : next >> at;

          copy_next = at == 0 ? 0 : copy_next << (bits_in_unit - at);
          window |= copy_next;
        }

        if(at == bits_in_unit) {
          ++in_pos;
          load_next();
          at = 0;
        }
      }

      while(current_unit < subsequence_size) {

        while(at < bits_in_unit) {

          last_state = state;

          const uint hit = table[state - number_of_states];

          // decode a symbol
          const STATE_TYPE next_state = (std::uint16_t) (hit & 0x0000FFFF);
          std::uint32_t taken = hit >> 24;

          state = (next_state << taken) | (~(mask << taken) & window);

          while(state < number_of_states) {
            shift = window >> taken;
            ++taken;
            state = (state << 1) | (~(mask << 1) & shift);
          }

          ++num_symbols_l;

          if(write_output) {
            if(out_pos < next_out_pos) {
              out_ptr[out_pos] = (hit & ((std::uint32_t) 0x00FF0000)) >> 16;
              ++out_pos;
            }
          }

          if(taken > 0) {
            copy_next = next;
            copy_next <<= bits_in_unit - taken;
          }

          else copy_next = 0;

          next >>= taken;
          window >>= taken;
          last_word_bit = at;
          at += taken;
          window |= copy_next;
          last_word_unit = current_unit;
        }

        // refill decoder window if necessary
        ++current_unit;
        ++in_pos;

        load_next();

        if(at == bits_in_unit) {
          at = 0;
        }

        else {
          at -= bits_in_unit;
          window = at == bits_in_unit ? 0 : window >> at;
          next = at == bits_in_unit ? 0 : next >> at;

          copy_next = at == 0 ? 0 : copy_next << (bits_in_unit - at);
          window |= copy_next;
        }
      }

      num_symbols = num_symbols_l;
      last_at = at;
    }

// Persistent scalar contexts implement every logical lane and barrier round.
struct ANSLane {
  std::uint32_t current=0, in_pos=0, processed=0, last_unit=0, last_bit=0;
  std::uint32_t symbols=0, last_at=0, out=0, next_out=0;
  UNIT_TYPE window=0, next=0;
  STATE_TYPE state=0, last_state=0;
  bool synced=false;
  uint4 pending[4] = {};
  unsigned writes=0;
};

void phase1_decode_subseq(
    size_t num_sequences, size_t threads_per_block,
    std::uint32_t subsequence_size, std::uint32_t total_num_subsequences,
    std::uint32_t table_size, UNIT_TYPE* in_ptr,
    const uint* __restrict__ table, uint4* sync_points,
    const std::uint32_t bits_in_unit, const std::uint32_t number_of_states,
    const STATE_TYPE initial_state, const std::uint32_t initial_bit) {
  const UNIT_TYPE mask=UNIT_TYPE(0)-1;
  const std::uint32_t shift=bits_in_unit-table_size;
  for(size_t team=0;team<num_sequences;++team) {
    std::vector<ANSLane> lanes(threads_per_block);
    const size_t end=std::min((team+1)*threads_per_block*4,
                             size_t(total_num_subsequences));
    for(size_t lane=0;lane<threads_per_block;++lane) {
      ANSLane &c=lanes[lane];
      const size_t gid=team*threads_per_block+lane;
      c.current=gid*4; c.in_pos=gid*subsequence_size*4;
      c.state=initial_state;
      c.last_at=gid==0?bits_in_unit-initial_bit:0;
      if(c.current<total_num_subsequences) {
        c.window=in_ptr[c.in_pos]; c.next=in_ptr[c.in_pos+1];
      }
    }
    // The source barrier follows each group of four subsequences. Read old
    // sync points for all lanes, then commit every lane's four staged writes.
    for(size_t round=0;round<threads_per_block;++round) {
      for(size_t lane=0;lane<threads_per_block;++lane) {
        ANSLane &c=lanes[lane]; c.writes=0;
        for(unsigned j=0;j<4 && !c.synced && c.current+j<end;++j) {
          decode_subsequence(subsequence_size,c.current+j,c.processed+j,
            mask,shift,c.last_at,c.in_pos,in_ptr,c.window,c.next,c.state,
            c.last_unit,c.last_bit,c.symbols,c.out,nullptr,c.next_out,table,
            bits_in_unit,number_of_states,c.last_at,c.last_state,false,false);
          if(c.processed>=4) {
            const uint4 prior=sync_points[c.current+j];
            if(prior.x==c.last_unit && prior.y==c.last_bit &&
               prior.w==c.last_state) c.synced=true;
          }
          c.pending[j]={c.last_unit,c.last_bit,c.symbols,c.last_state};
          ++c.writes;
        }
      }
      for(size_t lane=0;lane<threads_per_block;++lane) {
        ANSLane &c=lanes[lane];
        for(unsigned j=0;j<c.writes;++j) sync_points[c.current+j]=c.pending[j];
        c.current+=4; c.processed+=4;
      }
    }
  }
}

void phase2_synchronise_blocks(
    size_t threads_per_block, std::uint32_t subsequence_size,
    std::uint32_t total_num_subsequences, std::uint32_t table_size,
    std::uint32_t num_blocks, UNIT_TYPE* in_ptr,
    const uint* __restrict__ table, uint4* sync_points,
    SYMBOL_TYPE* block_synchronised, const std::uint32_t bits_in_unit,
    const std::uint32_t number_of_states, const STATE_TYPE initial_state) {
  (void)initial_state;
  const UNIT_TYPE mask=UNIT_TYPE(0)-1;
  const std::uint32_t shift=bits_in_unit-table_size;
  for(std::uint32_t seam=0;seam+1<num_blocks;++seam) {
    ANSLane base;
    base.current=(seam+1)*threads_per_block;
    const uint4 prior=sync_points[base.current-1];
    base.in_pos=(base.current-1)*subsequence_size+prior.x;
    base.last_unit=base.in_pos; base.last_bit=prior.y;
    base.state=prior.w; base.last_at=prior.y;
    base.window=in_ptr[base.in_pos]; base.next=in_ptr[base.in_pos+1];
    // Original phase2 uses team id, not lane id: all lanes redundantly decode
    // the SAME seam. Execute every lane but stage its identical write, avoiding
    // the original identical-write data race. Ascending seams is a serial
    // ordering of independent blocks; the original convergence loop remains.
    for(size_t round=0;round<threads_per_block;++round) {
      if(!base.synced && base.current<total_num_subsequences) {
        const uint4 old_point=sync_points[base.current];
        ANSLane result;
        uint4 point={};
        for(size_t lane=0;lane<threads_per_block;++lane) {
          ANSLane c=base;
          decode_subsequence(subsequence_size,c.current,c.processed,mask,
            shift,c.last_at,c.in_pos,in_ptr,c.window,c.next,c.state,
            c.last_unit,c.last_bit,c.symbols,c.out,nullptr,c.next_out,table,
            bits_in_unit,number_of_states,c.last_at,c.last_state,true,false);
          c.synced=old_point.x==c.last_unit && old_point.y==c.last_bit &&
                   old_point.w==c.last_state;
          point={c.last_unit,c.last_bit,c.symbols,c.last_state};
          result=c;
        }
        sync_points[base.current]=point;
        block_synchronised[seam+1]=result.synced?1:0;
        base=result;
      }
      ++base.current; ++base.processed;
    }
    // A short final block may reach its end before an equality point exists.
    if(base.current>=total_num_subsequences) block_synchronised[seam+1]=1;
  }
}

void phase3_copy_num_symbols_from_sync_points_to_aux(
    size_t num_sequences, 
    size_t threads_per_block,
    std::uint32_t total_num_subsequences,
    const uint4* __restrict__ sync_points,
    std::uint32_t* subsequence_output_sizes) {

  for (std::uint32_t gid = 0; gid < total_num_subsequences; gid++) {
    subsequence_output_sizes[gid] = sync_points[gid].z;
  }
}

void phase3_copy_num_symbols_from_aux_to_sync_points(
    size_t num_sequences, 
    size_t threads_per_block,
    std::uint32_t total_num_subsequences,
    uint4* sync_points,
    const std::uint32_t* __restrict__ subsequence_output_sizes) {

  for (std::uint32_t gid = 0; gid < total_num_subsequences; gid++) {
    sync_points[gid].z = subsequence_output_sizes[gid];
  }
}

void phase4_decode_write_output(
    size_t num_sequences, 
    size_t threads_per_block,
    std::uint32_t subsequence_size,
    std::uint32_t total_num_subsequences,
    std::uint32_t table_size,
    UNIT_TYPE* in_ptr,
    SYMBOL_TYPE* out_ptr,
    std::uint32_t output_size,
    const uint* __restrict__ table,
    const uint4* __restrict__ sync_points,
    const std::uint32_t bits_in_unit,
    const std::uint32_t number_of_states,
    const STATE_TYPE initial_state,
    const std::uint32_t initial_bit) {

  for (std::uint32_t gid = 0; gid < total_num_subsequences; gid++) {

    // mask
    const UNIT_TYPE mask = (UNIT_TYPE) (0) - 1;

    // shift
    const size_t shift = bits_in_unit - table_size;

    // start bit of last codeword in this subsequence
    std::uint32_t last_word_unit = 0;
    std::uint32_t last_word_bit = 0;

    // state
    STATE_TYPE state = initial_state;

    // number of symbols found in this subsequence
    std::uint32_t num_symbols = 0;

    // bit position of next codeword
    std::uint32_t last_at = 0;

    // last state in this subsequence
    STATE_TYPE last_state;

    std::uint32_t subsequences_processed = 0;

    std::uint32_t current_subsequence = gid;
    std::uint32_t in_pos = current_subsequence * subsequence_size;

    uint4 sync_point = sync_points[current_subsequence];
    uint4 next_sync_point = gid + 1 < total_num_subsequences ?
      sync_points[current_subsequence + 1] : uint4{};

    std::uint32_t out_pos = sync_point.z;
    std::uint32_t next_out_pos = gid == total_num_subsequences - 1 ?
      output_size : next_sync_point.z;

    if(gid > 0) {
      sync_point = sync_points[current_subsequence - 1];
      in_pos = (current_subsequence - 1) * subsequence_size;
      state = sync_point.w;
    }

    // sliding window
    UNIT_TYPE window = in_ptr[in_pos];
    UNIT_TYPE next = in_ptr[in_pos + 1];

    // start bit
    std::uint32_t start = bits_in_unit - initial_bit;

    if(gid > 0) {
      in_pos += sync_point.x;
      start = sync_point.y;

      window = in_ptr[in_pos];
      next = in_ptr[in_pos + 1];
    }

    // overflow from previous subsequence, decode, write output
    decode_subsequence(subsequence_size, current_subsequence,
        subsequences_processed, mask, shift,
        start, in_pos, in_ptr, window, next, state,
        last_word_unit, last_word_bit, num_symbols, out_pos, out_ptr,
        next_out_pos, table, bits_in_unit, number_of_states,
        last_at, last_state, true, true);

    // A leading source symbol can have a zero-bit code. At an exact final
    // subsequence boundary the source's at<32 loop stops before those last
    // zero-bit transitions. The original uncompressed length disambiguates
    // them: finish ONLY genuine zero-bit table edges, never invent input bits.
    if(gid+1==total_num_subsequences) {
      while(out_pos<next_out_pos) {
        const std::uint32_t hit=table[state-number_of_states];
        const STATE_TYPE base=hit&0xFFFFu;
        if((hit>>24)!=0 || base<number_of_states)
          throw std::runtime_error("ANS payload ended before its output length");
        out_ptr[out_pos++]=(hit>>16)&0xFFu;
        state=base;
      }
    }
  }
}

void cuhd::CUHDGPUDecoder::decode(
    UNIT_TYPE* d_input_buffer,
    size_t input_size,
    SYMBOL_TYPE* d_output_buffer,
    size_t output_size,
    std::uint32_t* d_table,
    uint4* d_sync_info,
    std::uint32_t* d_output_sizes,
    std::uint8_t* d_sequence_synced,
    STATE_TYPE initial_state,
    std::uint32_t initial_bit,
    std::uint32_t number_of_states,
    size_t max_codeword_length,
    size_t preferred_subsequence_size,
    size_t threads_per_block) 
{

  if(!d_input_buffer || !d_output_buffer || !d_table || !d_sync_info ||
     !d_output_sizes || !d_sequence_synced || !input_size || !output_size ||
     preferred_subsequence_size==0 || preferred_subsequence_size%4 ||
     threads_per_block==0 || threads_per_block>1024 ||
     initial_bit>32 || number_of_states<2 || number_of_states>32768 ||
     initial_state<number_of_states || initial_state>=2*number_of_states ||
     max_codeword_length==0 || max_codeword_length>31 ||
     input_size>UINT32_MAX/2 || output_size>UINT32_MAX)
    throw std::invalid_argument("Invalid ANS decode configuration");
  // Source lookahead crosses the last partial four-word subsequence. Keep the
  // exact compressed words and provide explicit zero extension, not UB reads.
  std::vector<UNIT_TYPE> padded(input_size+preferred_subsequence_size+2,0);
  std::copy(d_input_buffer,d_input_buffer+input_size,padded.begin());
  d_input_buffer=padded.data();
  size_t num_subseq = SDIV(input_size, preferred_subsequence_size);
  size_t num_sequences = SDIV(num_subseq, threads_per_block);
  //printf("#subseq=%lu #seq=%lu\n", num_subseq, num_sequences);

  const std::uint32_t bits_in_unit = sizeof(UNIT_TYPE) * 8;

  // launch phase 1 (intra-sequence synchronisation)
  phase1_decode_subseq(
      num_sequences, 
      threads_per_block,
      preferred_subsequence_size,
      num_subseq,
      max_codeword_length,
      d_input_buffer,
      d_table,
      d_sync_info,
      bits_in_unit,
      number_of_states,
      initial_state,
      initial_bit);

  // launch phase 2 (inter-sequence synchronisation)
  bool blocks_synchronised = true;

  do {
    phase2_synchronise_blocks(
        threads_per_block,
        preferred_subsequence_size,
        num_subseq,
        max_codeword_length,
        num_sequences,
        d_input_buffer,
        d_table,
        d_sync_info,
        d_sequence_synced,
        bits_in_unit,
        number_of_states,
        initial_state);

    // aux->retrieve_sync_data();

    bool zero_found = false;

    for(size_t i = 1; i < num_sequences; ++i) {
      if(d_sequence_synced[i] == 0) {
        zero_found = true;
        break;
      }
    }

    if(zero_found) {
      blocks_synchronised = false;
    }

    else {
      blocks_synchronised = true;
    }

  } while(!blocks_synchronised);

  // launch phase 3 (parallel prefix sum)

  phase3_copy_num_symbols_from_sync_points_to_aux(
    num_sequences, threads_per_block, num_subseq, d_sync_info, d_output_sizes);

  //thrust::device_ptr<std::uint32_t> thrust_sync_points(d_output_sizes);
  //thrust::exclusive_scan(thrust_sync_points,
  //thrust_sync_points + num_subseq, thrust_sync_points); 

  std::uint32_t *h_output_sizes = (std::uint32_t*) malloc ((num_subseq + 1) * sizeof(std::uint32_t));
  h_output_sizes[0] = 0;
  memcpy(h_output_sizes + 1, d_output_sizes, num_subseq * sizeof(std::uint32_t));

  for (int i = 1; i < num_subseq; i++) {
    h_output_sizes[i] += h_output_sizes[i-1];
  }
  memcpy(d_output_sizes, h_output_sizes, num_subseq * sizeof(std::uint32_t));


  free(h_output_sizes);

  phase3_copy_num_symbols_from_aux_to_sync_points(
    num_sequences, threads_per_block, num_subseq, d_sync_info, d_output_sizes);

  // launch phase 4 (final decoding)
  phase4_decode_write_output(
      num_sequences, 
      threads_per_block,
      preferred_subsequence_size,
      num_subseq,
      max_codeword_length,
      d_input_buffer,
      d_output_buffer,
      output_size,
      d_table,
      d_sync_info,
      bits_in_unit,
      number_of_states,
      initial_state,
      initial_bit);
}

