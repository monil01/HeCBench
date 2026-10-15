/* Copyright (c) 2020 Advanced Micro Devices, Inc. See LICENSE. */
#include "kernel.h"
// The ORIGINAL benchmark kernel has no numerical body. Separate TU/noLTO
// preserves every host call; this is not GPU launch/async emulation.
extern "C" void empty_kernel() {}
