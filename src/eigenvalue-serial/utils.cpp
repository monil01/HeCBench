#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <string>

static bool positiveInt(const char *text, int &value)
{
  char *end = NULL;
  errno = 0;
  long parsed = std::strtol(text, &end, 10);
  if (errno || end == text || *end || parsed <= 0 || parsed > INT_MAX) return false;
  value = static_cast<int>(parsed);
  return true;
}

static void error(std::string errorMsg)
{
  std::cout<<"Error: "<<errorMsg<<std::endl;
}

static int isPowerOf2(int val)
{
  long long _val = val;
  if((_val & (-_val))-_val == 0 && _val != 0)
    return 0;
  else
    return 1;
}

static int roundToPowerOf2(int val)
{
  int bytes = sizeof(int);
  val--;
  for(int i = 0; i < bytes; i++)
    val |= val >> (1<<i);
  val++;
  return val;
}


static int fillRandom(
    float * arrayPtr,
    const int width,
    const int height,
    const float rangeMin,
    const float rangeMax,
    unsigned int seed=123)
{
  if(!arrayPtr)
  {
    error("Cannot fill array. NULL pointer.");
    return 1;
  }
  if(!seed)
  {
    seed = (unsigned int)time(NULL);
  }
  srand(seed);
  double range = double(rangeMax - rangeMin) + 1.0;
  /* random initialisation of input */
  for(int i = 0; i < height; i++)
    for(int j = 0; j < width; j++)
    {
      int index = i*width + j;
      arrayPtr[index] = rangeMin + float(range*rand()/(RAND_MAX + 1.0));
    }
  return 0;
}


#ifdef DEBUG
static void printArray(
    const std::string header,
    const float * data,
    const int width,
    const int height)
{
  std::cout<<"\n"<<header<<"\n";
  for(int i = 0; i < height; i++)
  {
    for(int j = 0; j < width; j++)
    {
      std::cout<<data[i*width+j]<<" ";
    }
    std::cout<<"\n";
  }
  std::cout<<"\n";
}
#endif

static bool compare(const float *refData, const float *data,
                    const int length, const float epsilon = 1e-6f)
{
  float error = 0.0f;
  float ref = 0.0f;
  for(int i = 1; i < length; ++i)
  {
    float diff = refData[i] - data[i];
    error += diff * diff;
    ref += refData[i] * refData[i];
  }
  float normRef =::sqrtf((float) ref);
  if (::fabs((float) ref) < 1e-7f)
  {
    return false;
  }
  float normError = ::sqrtf((float) error);
  error = normError / normRef;
  return error < epsilon;
}




#define CHECK_ALLOCATION(actual, msg) \
  if(actual == NULL) \
{ \
  error(msg); \
  std::cout << "Location : " << __FILE__ << ":" << __LINE__<< std::endl; \
  return 1; \
}


