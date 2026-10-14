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

#ifndef SCORE_VECTOR_H_
#define SCORE_VECTOR_H_

#include "../util/simd.h"

template<typename _score>
struct score_traits
{
	static const unsigned channels = 1;
	enum { zero = 0, byte_size = 4 };
	typedef bool Mask;
};

template<>
struct score_traits<uint8_t>
{
	//static const unsigned channels = 16;
	enum { channels = 16, zero = 0x00, byte_size = 1 };
	typedef uint16_t Mask;
};

template<typename _score>
struct score_vector
{ };

#ifdef DIAMOND_SCALAR_BYTES

template<>
struct score_vector<uint8_t>
{

	score_vector()
	{
		//data_ = bytes_set1_epi8(score_traits<uint8_t>::zero);
		data_ = bytes_setzero_si128();
	}

	explicit score_vector(char x):
		data_ (bytes_set(x))
	{ }

	explicit score_vector(Scalar_bytes data):
		data_ (data)
	{ }

	explicit score_vector(unsigned a, const Scalar_bytes &seq)
	{
#ifdef DIAMOND_SCALAR_SHUFFLE
		set_ssse3(a, seq);
#else
		set_generic(a, seq);
#endif
	}

	void set_ssse3(unsigned a, const Scalar_bytes &seq)
	{
#ifdef DIAMOND_SCALAR_SHUFFLE
		const Scalar_bytes *row = reinterpret_cast<const Scalar_bytes*>(&score_matrix.matrix8u()[a << 5]);

		Scalar_bytes high_mask = bytes_slli_epi16(bytes_and_si128(seq, bytes_set1_epi8('\x10')), 3);
		Scalar_bytes seq_low = bytes_or_si128(seq, high_mask);
		Scalar_bytes seq_high = bytes_or_si128(seq, bytes_xor_si128(high_mask, bytes_set1_epi8('\x80')));

		Scalar_bytes r1 = bytes_load_si128(row);
		Scalar_bytes r2 = bytes_load_si128(row+1);
		Scalar_bytes s1 = bytes_shuffle_epi8(r1, seq_low);
		Scalar_bytes s2 = bytes_shuffle_epi8(r2, seq_high);
		data_ = bytes_or_si128(s1, s2);
#endif
	}
	
	void set_generic(unsigned a, const Scalar_bytes &seq)
	{
		const uint8_t* row (&score_matrix.matrix8u()[a<<5]);
		const uint8_t* seq_ptr (reinterpret_cast<const uint8_t*>(&seq));
		uint8_t* dest (reinterpret_cast<uint8_t*>(&data_));
		for(unsigned i=0;i<16;i++)
			*(dest++) = row[*(seq_ptr++)];
	}

	score_vector(const uint8_t* s):
		data_ (bytes_loadu_si128(reinterpret_cast<const Scalar_bytes*>(s)))
	{ }

	score_vector operator+(const score_vector &rhs) const
	{
		return score_vector (bytes_adds_epu8(data_, rhs.data_));
	}

	score_vector operator-(const score_vector &rhs) const
	{
		return score_vector (bytes_subs_epu8(data_, rhs.data_));
	}

	score_vector& operator-=(const score_vector &rhs)
	{
		data_ = bytes_subs_epu8(data_, rhs.data_);
		return *this;
	}

	score_vector& operator++()
	{
		data_ = bytes_adds_epu8(data_, bytes_set(1));
		return *this;
	}

	Scalar_bytes operator==(const score_vector &rhs) const
	{
		return bytes_cmpeq_epi8(data_, rhs.data_);
	}

	void unbias(const score_vector &bias)
	{ this->operator -=(bias); }

	int operator [](unsigned i) const
	{
		return *(((uint8_t*)&data_)+i);
	}

	void set(unsigned i, uint8_t v)
	{
		*(((uint8_t*)&data_)+i) = v;
	}

	score_vector& max(const score_vector &rhs)
	{
		data_ = bytes_max_epu8(data_, rhs.data_);
		return *this;
	}

	score_vector& min(const score_vector &rhs)
	{
		data_ = bytes_min_epu8(data_, rhs.data_);
		return *this;
	}

	friend score_vector max(const score_vector& lhs, const score_vector &rhs)
	{
		return score_vector (bytes_max_epu8(lhs.data_, rhs.data_));
	}

	friend score_vector min(const score_vector& lhs, const score_vector &rhs)
	{
		return score_vector (bytes_min_epu8(lhs.data_, rhs.data_));
	}

	uint16_t cmpeq(const score_vector &rhs) const
	{
		return bytes_movemask_epi8(bytes_cmpeq_epi8(data_, rhs.data_));
	}

	Scalar_bytes cmpeq2(const score_vector &rhs) const
	{
		return bytes_cmpeq_epi8(data_, rhs.data_);
	}

	uint16_t cmpgt(const score_vector &rhs) const
	{
		return bytes_movemask_epi8(bytes_cmpgt_epi8(data_, rhs.data_));
	}

	void store(uint8_t *ptr) const
	{
		bytes_storeu_si128((Scalar_bytes*)ptr, data_);
	}

	bool operator>(score_vector<uint8_t> cmp) const
	{
		const score_vector<uint8_t> s = *this - cmp;
#ifdef DIAMOND_SCALAR_TEST
		return bytes_testz_si128(s.data_, s.data_) == 0;
#else
		return bytes_movemask_epi8(bytes_cmpeq_epi8(s.data_, bytes_setzero_si128())) == 0xFFFF;
#endif
	}

	friend std::ostream& operator<<(std::ostream &s, score_vector v)
	{
		uint8_t x[16];
		v.store(x);
		for (unsigned i = 0; i < 16; ++i)
			printf("%3i ", (int)x[i]);
		return s;
	}

	Scalar_bytes data_;

};

#endif

#endif /* SCORE_VECTOR_H_ */
