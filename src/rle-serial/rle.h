#pragma once

// A null input represents the source benchmark's constant iterator of ones.
int encode(const int *input, int size, int *keys, int *lengths);
