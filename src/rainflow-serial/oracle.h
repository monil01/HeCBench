#ifndef RAINFLOW_SERIAL_ORACLE_H
#define RAINFLOW_SERIAL_ORACLE_H
#include <vector>
#include <cmath>

// Independent derivative-event turning points and value-list ASTM rule
// implementation. Production uses integer indices into its own extrema stack.
static std::vector<double3> independent_cycles(const double *history,int n)
{
  std::vector<double> turning,open;
  turning.push_back(history[0]);
  int previous_direction=0;
  for(int i=1;i<n;++i) {
    int direction=history[i]>history[i-1]?1:history[i]<history[i-1]?-1:0;
    if(direction && previous_direction && direction!=previous_direction)
      turning.push_back(history[i-1]);
    if(direction) previous_direction=direction;
  }
  // Retain source duplicate endpoint for a constant/two-point history.
  turning.push_back(history[n-1]);
  std::vector<double3> cycles;
  for(double value:turning) {
    open.push_back(value);
    while(open.size()>=3) {
      size_t count=open.size();
      double newest=std::fabs(open[count-1]-open[count-2]);
      double earlier=std::fabs(open[count-2]-open[count-3]);
      if(newest<earlier) break;
      cycles.push_back({count==3?0.5:1.0,earlier,(open[count-3]+open[count-2])/2});
      if(count==3) open.erase(open.begin());
      else open.erase(open.end()-3,open.end()-1);
    }
  }
  for(size_t i=1;i<open.size();++i)
    cycles.push_back({0.5,std::fabs(open[i]-open[i-1]),(open[i]+open[i-1])/2});
  return cycles;
}

static bool cycle_equal(const double3 *actual,int n,const std::vector<double3>& expected)
{
  if(n<0 || size_t(n)!=expected.size()) return false;
  for(int i=0;i<n;++i) {
    const auto &a=actual[i],&e=expected[i];
    if(!std::isfinite(a.x)||!std::isfinite(a.y)||!std::isfinite(a.z)||
       a.x!=e.x || a.y!=e.y || a.z!=e.z) return false;
  }
  return true;
}
#endif
