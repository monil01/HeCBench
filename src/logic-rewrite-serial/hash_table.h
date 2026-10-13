#include "serial_ops.h"
#pragma once
#include <climits>
#include "common.h"





template <typename KeyT, typename ValueT>
class HashTable {
    static_assert(sizeof(uint32) == 4, "Size of uint32 must be 4 bytes.");
    static_assert(sizeof(uint64) == 8, "Size of uint64 must be 8 bytes.");
    static_assert(
        std::is_same<KeyT, uint32>::value || std::is_same<KeyT, uint64>::value, 
        "Not supported key data type."
    );
    static_assert(
        std::is_same<ValueT, uint32>::value || std::is_same<ValueT, uint64>::value, 
        "Not supported value data type."
    );

public:
    HashTable() = delete;
     HashTable(int capacity) {
        this->capacity = capacity;

        hostAlloc(&keys, capacity * sizeof(KeyT));
        hostAlloc(&values, capacity * sizeof(ValueT));
        hostSet(keys, 0xff, capacity * sizeof(KeyT));
        hostSet(values, 0xff, capacity * sizeof(ValueT));
        allocated = true;
    }

     ~HashTable() {
        freeMem();
    }

     void freeMem() {
        if (allocated) {
            hostFree(keys);
            hostFree(values);
            allocated = false;
        }
    }

     void insert_batch_no_update(const KeyT * keys, const ValueT * values, const int len);
     void insert_batch_no_update_masked(const KeyT * keys, const ValueT * values, const int * mask, const int len);
     void retrieve_batch(const KeyT * keys, ValueT * values, const int len);
     void retrieve_batch_masked(const KeyT * keys, ValueT * values, const int * mask, const int len);
     int retrieve_all(KeyT * keys, ValueT * values, const int buffer_len, const int sorted = 0);
     int get_capacity() {return capacity;}
     KeyT * get_keys_storage() {return keys;}
     ValueT * get_values_storage() {return values;}

      inline static constexpr KeyT empty_key() {
        if (std::is_same<KeyT, uint32>::value)
            return UINT_MAX;
        else
            return ULLONG_MAX;
    }
      inline static constexpr ValueT empty_value() {
        if (std::is_same<ValueT, uint32>::value)
            return UINT_MAX;
        else
            return ULLONG_MAX;
    }

private:
    KeyT * keys;
    ValueT * values;
    int capacity;
    bool allocated;
};





template <typename KeyT, typename ValueT>
constexpr KeyT get_hashtable_empty_key() {
    if constexpr (std::is_same<KeyT, uint32>::value || std::is_same<KeyT, uint64>::value || 
                  std::is_same<ValueT, uint32>::value || std::is_same<ValueT, uint64>::value)
        return HashTable<KeyT, ValueT>::empty_key();
    else {
        static_assert(
            std::is_same<KeyT, int>::value, "Not supported key data type."
        );
        return -1;
    }
}

template <typename KeyT, typename ValueT>
constexpr ValueT get_hashtable_empty_value() {
    if constexpr (std::is_same<KeyT, uint32>::value || std::is_same<KeyT, uint64>::value || 
                  std::is_same<ValueT, uint32>::value || std::is_same<ValueT, uint64>::value)
        return HashTable<KeyT, ValueT>::empty_value();
    else {
        static_assert(
            std::is_same<ValueT, int>::value, "Not supported value data type."
        );
        return -1;
    }
}



template <typename KeyT, typename ValueT>
const KeyT HASHTABLE_EMPTY_KEY = get_hashtable_empty_key<KeyT, ValueT>();

template <typename KeyT, typename ValueT>
const ValueT HASHTABLE_EMPTY_VALUE = get_hashtable_empty_value<KeyT, ValueT>();

template <typename KeyT>
const KeyT SET_EMPTY_KEY = get_hashtable_empty_key<KeyT, KeyT>();

template <int capacity>
  constexpr int maybeGetPrime() {
    
    
    if constexpr (capacity == 32)
        return 31;
    if constexpr (capacity == 64)
        return 61;
    if constexpr (capacity == 128)
        return 127;
    if constexpr (capacity == 256)
        return 251;
    if constexpr (capacity == 512)
        return 509;
    if constexpr (capacity == 1024)
        return 1021;
    return capacity;
}

 inline uint64 hash(uint64 x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccd;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53;
    x ^= x >> 33;
    return x;
}

 inline uint32 hash(uint32 x) {
    x ^= x >> 16;
    x *= 0x85ebca6b;
    x ^= x >> 13;
    x *= 0xc2b2ae35;
    x ^= x >> 16;
    return x;
}

 inline uint32 hash(int x) {
    return hash((uint32)x);
}

 inline uint32 rotl32(uint32 x, int r) {
    return (x << r) | (x >> (32 - r));
}

 inline uint32 hashArray(const void * pArray, int nBytes) {
    
    
    
    int nBlocks = nBytes / 4;
    unsigned h1 = 2023;

    const unsigned c1 = 0xcc9e2d51;
    const unsigned c2 = 0x1b873593;

    const unsigned * puArray = (unsigned *) pArray;

    for (int i = 0; i < nBlocks; i++) {
        unsigned k1 = puArray[i];

        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        
        h1 ^= k1;
        h1 = rotl32(h1, 13);
        h1 = h1 * 5 + 0xe6546b64;
    }

    h1 ^= nBytes;
    h1 = hash(h1);
    return h1;
}

template <typename KeyT, typename ValueT>
 void insert_batch_no_update_kernel(KeyT * ht_keys, ValueT * ht_values, 
                                              const KeyT * keys, const ValueT * values, 
                                              const int len, const int capacity) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < len) {
        KeyT key = keys[idx];
        ValueT value = values[idx];
        KeyT loc = hash(key);
        loc = loc % capacity;

        while (true) {
            KeyT prev = sequentialCAS(&ht_keys[loc], HASHTABLE_EMPTY_KEY<KeyT, ValueT>, key);
            if (prev == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
                
                ht_values[loc] = value;
                return;
            } else if (prev == key) {
                
                return;
            }

            loc = (loc + 1) % capacity;
        }
    }
}

template <typename KeyT, typename ValueT>
 void insert_batch_no_update_masked_kernel(KeyT * ht_keys, ValueT * ht_values, 
                                                     const KeyT * keys, const ValueT * values, const int * mask,
                                                     const int len, const int capacity) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < len && mask[idx] == 1) {
        KeyT key = keys[idx];
        ValueT value = values[idx];
        KeyT loc = hash(key);
        loc = loc % capacity;

        while (true) {
            KeyT prev = sequentialCAS(&ht_keys[loc], HASHTABLE_EMPTY_KEY<KeyT, ValueT>, key);
            if (prev == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
                
                ht_values[loc] = value;
                return;
            } else if (prev == key) {
                
                return;
            }

            loc = (loc + 1) % capacity;
        }
    }
}

template <typename KeyT, typename ValueT>
 void retrieve_batch_kernel(KeyT * ht_keys, ValueT * ht_values, 
                                      const KeyT * keys, ValueT * values,
                                      const int len, const int capacity) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < len) {
        KeyT key = keys[idx];
        KeyT loc = hash(key);
        loc = loc % capacity;

        while (true) {
            if (ht_keys[loc] == key) {
                values[idx] = ht_values[loc];
                return;
            } else if (ht_keys[loc] == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
                values[idx] = HASHTABLE_EMPTY_VALUE<KeyT, ValueT>;
                return;
            }

            loc = (loc + 1) % capacity;
        }
    }
}

template <typename KeyT, typename ValueT>
 void retrieve_batch_masked_kernel(KeyT * ht_keys, ValueT * ht_values, 
                                             const KeyT * keys, ValueT * values, const int * mask,
                                             const int len, const int capacity) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < len  && mask[idx] == 1) {
        KeyT key = keys[idx];
        KeyT loc = hash(key);
        loc = loc % capacity;

        while (true) {
            if (ht_keys[loc] == key) {
                values[idx] = ht_values[loc];
                return;
            } else if (ht_keys[loc] == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
                values[idx] = HASHTABLE_EMPTY_VALUE<KeyT, ValueT>;
                return;
            }

            loc = (loc + 1) % capacity;
        }
    }
}


template <typename KeyT, typename ValueT>
 void getEntryIndicator(int * indicator, KeyT * ht_keys, const int capacity) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx < capacity) {
        indicator[idx] = (ht_keys[idx] != HASHTABLE_EMPTY_KEY<KeyT, ValueT>);
    }
}

template <typename KeyT, typename ValueT>
 void gatherKeyValues(const int * scanned_indicator, const KeyT * ht_keys, const ValueT * ht_values, 
                                KeyT * keys, ValueT * values, const int capacity) {
    int idx = workBlock.x * workWidth.x + workItem.x;
    if (idx == 0) {
        if (scanned_indicator[0] == 1) {
            keys[0] = ht_keys[0];
            values[0] = ht_values[0];
        }
    } else if (idx < capacity) {
        if (scanned_indicator[idx] > scanned_indicator[idx - 1]) {
            int dst_idx = scanned_indicator[idx] - 1;
            keys[dst_idx] = ht_keys[idx];
            values[dst_idx] = ht_values[idx];
        }
    }
}

template <typename KeyT, typename ValueT>
 void HashTable<KeyT, ValueT>::insert_batch_no_update(const KeyT * keys, const ValueT * values, const int len) {
    launch(NUM_BLOCKS(len, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { insert_batch_no_update_kernel<KeyT, ValueT>(
        this->keys, this->values, keys, values, len, capacity
    ); });
    
}

template <typename KeyT, typename ValueT>
 void HashTable<KeyT, ValueT>::insert_batch_no_update_masked(const KeyT * keys, const ValueT * values, 
                                                                     const int * mask, const int len) {
    launch(NUM_BLOCKS(len, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { insert_batch_no_update_masked_kernel<KeyT, ValueT>(
        this->keys, this->values, keys, values, mask, len, capacity
    ); });
    
}

template <typename KeyT, typename ValueT>
 void HashTable<KeyT, ValueT>::retrieve_batch(const KeyT * keys, ValueT * values, const int len) {
    launch(NUM_BLOCKS(len, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { retrieve_batch_kernel<KeyT, ValueT>(
        this->keys, this->values, keys, values, len, capacity
    ); });
    
}

template <typename KeyT, typename ValueT>
 void HashTable<KeyT, ValueT>::retrieve_batch_masked(const KeyT * keys, ValueT * values, const int * mask, const int len) {
    launch(NUM_BLOCKS(len, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { retrieve_batch_masked_kernel<KeyT, ValueT>(
        this->keys, this->values, keys, values, mask, len, capacity
    ); });
    
}

template <typename KeyT, typename ValueT>
 int HashTable<KeyT, ValueT>::retrieve_all(KeyT * keys, ValueT * values, const int buffer_len, const int sorted) {
    int num_entries;
    int * indicator;
    hostAlloc(&indicator, capacity * sizeof(int));

    launch(NUM_BLOCKS(capacity, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { getEntryIndicator<KeyT, ValueT>(indicator, this->keys, capacity); });
    hostSynchronize();
    serial::inclusive_scan(serial::device, indicator, indicator + capacity, indicator);
    hostSynchronize();
    hostCopy(&num_entries, &indicator[capacity - 1], sizeof(int), 0);

    if (num_entries > buffer_len) {
        printf("[HashTable::retrieve_all] Error: provided buffer len is smaller than number of entries!\n");
        hostFree(indicator);
        return 0;
    }

    launch(NUM_BLOCKS(capacity, THREAD_PER_BLOCK), THREAD_PER_BLOCK, [&] { gatherKeyValues<KeyT, ValueT>(
        indicator, this->keys, this->values, keys, values, capacity
    ); });
    hostSynchronize();

    if (sorted) {
        
        
        serial::sort_by_key(serial::device, values, values + num_entries, keys);
        hostSynchronize();
    }

    hostFree(indicator);
    return num_entries;
}



 inline void unbindAndNodeKeys(const uint64 key, uint32 * lit1, uint32 * lit2) {
    *lit2 = (uint32)(key & 0xffffffffUL);
    *lit1 = (uint32)(key >> 32);
}

 inline uint64 formAndNodeKey(const int lit1, const int lit2) {
    
    uint32 uLit1 = (uint32)lit1;
    uint32 uLit2 = (uint32)lit2;
    uint64 key = ((uint64)uLit1) << 32 | uLit2;
    return key;
}

 inline uint32 checkTrivialAndCases(int lit1, int lit2) {
    if (lit1 == lit2)
        return (uint32)lit1;
    if (lit1 == dUtils::AigNodeNot(lit2))
        return (uint32)dUtils::AigConst0;
    if (lit1 == dUtils::AigConst1)
        return (uint32)lit2;
    if (lit2 == dUtils::AigConst1)
        return (uint32)lit1;
    if (lit1 == dUtils::AigConst0 || lit2 == dUtils::AigConst0)
        return (uint32)dUtils::AigConst0;
    
    
    return HASHTABLE_EMPTY_VALUE<uint64, uint32>;
}






template <typename KeyT, typename ValueT>
 inline ValueT retrieve_single(const KeyT * ht_keys, const ValueT * ht_values, 
                                  const KeyT key, const int capacity) {
    KeyT loc = hash(key);
    loc = loc % capacity;

    while (true) {
        if (ht_keys[loc] == key) {
            return ht_values[loc];
        } else if (ht_keys[loc] == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
            return HASHTABLE_EMPTY_VALUE<KeyT, ValueT>;
        }
        loc = (loc + 1) % capacity;
    }
}

template <typename KeyT, typename ValueT>
 inline uint32 insert_single_no_update(KeyT * ht_keys, ValueT * ht_values, 
                                        const KeyT key, const ValueT value, const int capacity) {
    KeyT loc = hash(key);
    loc = loc % capacity;

    while (true) {
        KeyT prev = sequentialCAS(&ht_keys[loc], HASHTABLE_EMPTY_KEY<KeyT, ValueT>, key);
        if (prev == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
            
            ht_values[loc] = value;
            return 2;
        } else if (prev == key) {
            
            return ht_values[loc];
        }

        loc = (loc + 1) % capacity;
    }
}

template <typename KeyT, typename ValueT>
 inline ValueT retrieve_single_volatile(volatile const KeyT * ht_keys, volatile const ValueT * ht_values, 
                                  const KeyT key, const int capacity) {
    KeyT loc = hash(key);
    loc = loc % capacity;

    while (true) {
        if (ht_keys[loc] == key) {
            return ht_values[loc];
        } else if (ht_keys[loc] == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
            return HASHTABLE_EMPTY_VALUE<KeyT, ValueT>;
        }
        loc = (loc + 1) % capacity;
    }
}

template <typename KeyT, typename ValueT>
 inline uint32 insert_single_no_update_volatile(volatile KeyT * ht_keys, volatile ValueT * ht_values, 
                                        const KeyT key, const ValueT value, const int capacity) {
    KeyT loc = hash(key);
    loc = loc % capacity;

    while (true) {
        KeyT prev = sequentialCAS((KeyT *)&ht_keys[loc], HASHTABLE_EMPTY_KEY<KeyT, ValueT>, key);
        if (prev == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
            
            ht_values[loc] = value;
            return 2;
        } else if (prev == key) {
            
            return ht_values[loc];
        }

        loc = (loc + 1) % capacity;
    }
}





template <typename KeyT, typename ValueT>
 inline void st_map_clear(KeyT * ht_keys, ValueT * ht_values, const int capacity) {
    for (int i = 0; i < capacity; i++) {
        ht_keys[i] = HASHTABLE_EMPTY_KEY<KeyT, ValueT>;
        ht_values[i] = HASHTABLE_EMPTY_VALUE<KeyT, ValueT>;
    }
}

template <typename KeyT, typename ValueT>
 inline ValueT st_map_insert_or_query(KeyT * ht_keys, ValueT * ht_values, 
                                                         const KeyT key, const ValueT value, const int capacity) {
    
    
    int loc = (int)hash(key);
    loc = loc % capacity;
    while (true) {
        if (ht_keys[loc] == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
            ht_keys[loc] = key;
            ht_values[loc] = value;
            return value;
        } else if (ht_keys[loc] == key) {
            return ht_values[loc];
        }
        loc = (loc + 1) % capacity;
    }
}

template <typename KeyT, typename ValueT>
 inline ValueT st_map_query(const KeyT * ht_keys, const ValueT * ht_values, 
                                               const KeyT key, const int capacity) {
    int loc = (int)hash(key);
    loc = loc % capacity;
    while (true) {
        if (ht_keys[loc] == key) {
            return ht_values[loc];
        } else if (ht_keys[loc] == HASHTABLE_EMPTY_KEY<KeyT, ValueT>) {
            return HASHTABLE_EMPTY_VALUE<KeyT, ValueT>;
        }
        loc = (loc + 1) % capacity;
    }
}

template <typename KeyT>
 inline void st_set_clear(KeyT * ht_keys, const int capacity) {
    for (int i = 0; i < capacity; i++) {
        ht_keys[i] = SET_EMPTY_KEY<KeyT>;
    }
}

template <typename KeyT>
 inline bool st_set_insert(KeyT * ht_keys, const KeyT key, const int capacity) {
    int loc = (int)hash(key);
    loc = loc % capacity;
    while (true) {
        if (ht_keys[loc] == SET_EMPTY_KEY<KeyT>) {
            ht_keys[loc] = key;
            return true;
        } else if (ht_keys[loc] == key) {
            return false;
        }
        loc = (loc + 1) % capacity;
    }
    assert(0);
}

template <typename KeyT>
 inline int st_set_locate(const KeyT * ht_keys, const KeyT key, const int capacity) {
    int loc = (int)hash(key);
    loc = loc % capacity;
    while (true) {
        if (ht_keys[loc] == key) {
            return loc;
        } else if (ht_keys[loc] == SET_EMPTY_KEY<KeyT>) {
            return -1;
        }
        loc = (loc + 1) % capacity;
    }
    assert(0);
}
