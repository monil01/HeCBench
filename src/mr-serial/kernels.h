void mr32_sf(
  const uint32_t *__restrict bases,
  const uint32_t *__restrict n32,
  int *__restrict val,
  int iter)
{
  for (int j = 0; j < iter; j++) {
    int n = n32[j];
    for (int cnt = 1; cnt <= BASES_CNT32; cnt++) {
      *val += straightforward_mr32(bases, cnt, n);
    }
  }
}

void mr32_eff(
  const uint32_t *__restrict bases,
  const uint32_t *__restrict n32,
  int *__restrict val,
  int iter)
{
  for (int j = 0; j < iter; j++) {
    int n = n32[j];
    for (int cnt = 1; cnt <= BASES_CNT32; cnt++) {
      *val += efficient_mr32(bases, cnt, n);
    }
  }
}
