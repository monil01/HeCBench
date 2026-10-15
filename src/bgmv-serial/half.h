// Original OMP scalar binary16 type; host compiler only, no accelerator header.
#pragma once
using half = _Float16;
static_assert(sizeof(half) == 2, "source requires IEEE binary16 storage");
