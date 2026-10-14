/****
DIAMOND protein aligner
Copyright (C) 2013-2017 Benjamin Buchfink <buchfink@gmail.com>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
****/

#ifndef SSE_DIST_H_
#define SSE_DIST_H_

#include "../basic/reduction.h"
#include "../basic/value.h"
#include "../util/simd.h"

#ifdef DIAMOND_SCALAR_SHUFFLE
inline Scalar_bytes reduce_seq_ssse3(const Scalar_bytes &seq)
{
	const Scalar_bytes *row = reinterpret_cast<const Scalar_bytes*>(Reduction::reduction.map8());
	Scalar_bytes high_mask = bytes_slli_epi16(bytes_and_si128(seq, bytes_set1_epi8('\x10')), 3);
	Scalar_bytes seq_low = bytes_or_si128(seq, high_mask);
	Scalar_bytes seq_high = bytes_or_si128(seq, bytes_xor_si128(high_mask, bytes_set1_epi8('\x80')));

	Scalar_bytes r1 = bytes_load_si128(row);
	Scalar_bytes r2 = bytes_load_si128(row+1);
	Scalar_bytes s1 = bytes_shuffle_epi8(r1, seq_low);
	Scalar_bytes s2 = bytes_shuffle_epi8(r2, seq_high);
	return bytes_or_si128(s1, s2);
}
#endif

#ifdef DIAMOND_SCALAR_BYTES
inline Scalar_bytes reduce_seq_generic(const Scalar_bytes &seq)
{
	Scalar_bytes r;
	Letter* s = (Letter*)&seq;
	uint8_t* d = (uint8_t*)&r;
	for(unsigned i=0;i<16;++i)
		*(d++) = Reduction::reduction(*(s++));
	return r;
}

inline Scalar_bytes reduce_seq(const Scalar_bytes &seq)
{
#ifdef DIAMOND_SCALAR_SHUFFLE
	return reduce_seq_ssse3(seq);
#else
	return reduce_seq_generic(seq);
#endif
}
#endif

inline unsigned match_block_reduced(const Letter *x, const Letter *y)
{
#ifdef DIAMOND_SCALAR_BYTES
	static const Scalar_bytes mask = bytes_set1_epi8(0x7F);
	Scalar_bytes r1 = bytes_loadu_si128 ((Scalar_bytes const*)(x));
	Scalar_bytes r2 = bytes_loadu_si128 ((Scalar_bytes const*)(y));
	r2 = bytes_and_si128(r2, mask);
	r1 = reduce_seq(r1);
	r2 = reduce_seq(r2);
	return bytes_movemask_epi8(bytes_cmpeq_epi8(r1, r2));
#else
	unsigned r = 0;
	for (int i = 15; i >= 0; --i) {
		r <<= 1;
		if (Reduction::reduction(x[i]) == Reduction::reduction(y[i]))
			r |= 1;		
	}
	return r;
#endif
}

inline uint64_t reduced_match32(const Letter* q, const Letter *s, unsigned len)
{
	uint64_t x = match_block_reduced(q + 16, s + 16) << 16 | match_block_reduced(q, s);
	if(len < 32)
		x &= (1 << len) - 1;
	return x;
}

#endif /* SSE_DIST_H_ */
