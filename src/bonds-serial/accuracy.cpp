#define main benchmark_main
#include "bondsEngine.cpp"
#undef main

int main() {
  int serial = 0;
  size_t checked = 0;
  for (int year = 1900; year <= 2020; ++year) {
    const bool leap = year == 1900 || (year%4 == 0 && (year%100 != 0 || year%400 == 0));
    const int lengths[] = {31, leap?29:28,31,30,31,30,31,31,30,31,30,31};
    for (int month = 1; month <= 12; ++month) {
      for (int day = 1; day <= lengths[month-1]; ++day) {
        ++serial;
        const bondsDateStruct a = intializeDateKernelGpu(day,month,year);
        const bondsDateStruct b = intializeDateKernelCpu(day,month,year);
        if (a.dateSerialNum != serial || b.dateSerialNum != serial) {
          printf("FAIL calendar %d-%d-%d\n", year,month,day); return 1;
        }
        ++checked;
      }
    }
  }
  const bondsDateStruct january = intializeDateKernelGpu(31,1,2000);
  const bondsDateStruct february = advanceDateGpu(january,1);
  if (february.day != 29 || february.month != 2 || february.year != 2000)
    return 1;
  printf("PASS %zu independent calendar serials and leap-month advance\n",checked);
  return 0;
}
