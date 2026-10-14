#include "points2image.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

static_assert(sizeof(float)==4 && sizeof(double)==8,"Daphne binary precision");

static size_t remaining(std::istream& input) {
  const auto here=input.tellg();
  input.seekg(0,std::ios::end);
  const auto end=input.tellg();
  input.seekg(here);
  if(here<0 || end<here || !input) throw std::runtime_error("Invalid binary data stream.");
  return static_cast<size_t>(end-here);
}
static void read_exact(std::istream& in,void* dst,size_t bytes,const char* message) {
  if(bytes>static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) ||
     !in.read(static_cast<char*>(dst),static_cast<std::streamsize>(bytes)))
    throw std::runtime_error(message);
}
static size_t image_elements(int32_t width,int32_t height) {
  if(width<=0 || height<=0 || static_cast<size_t>(width)>SIZE_MAX/height/16)
    throw std::runtime_error("Invalid image dimensions.");
  return static_cast<size_t>(width)*height;
}
int read_case_count(std::istream& in) {
  int32_t count;
  read_exact(in,&count,4,"Error reading the number of testcases.");
  if(count<1) throw std::runtime_error("Invalid number of testcases.");
  return count;
}
Frame read_frame(std::istream& in) {
  Frame frame;
  read_exact(in,&frame.cloud.height,4,"Error reading the next point cloud.");
  read_exact(in,&frame.cloud.width,4,"Error reading the next point cloud.");
  read_exact(in,&frame.cloud.point_step,4,"Error reading the next point cloud.");
  if(frame.cloud.height<0 || frame.cloud.width<0 || frame.cloud.point_step<20 ||
     frame.cloud.point_step%4 || (frame.cloud.height &&
      static_cast<size_t>(frame.cloud.width)>SIZE_MAX/frame.cloud.height/frame.cloud.point_step))
    throw std::runtime_error("Invalid point cloud dimensions or byte stride.");
  const size_t bytes=static_cast<size_t>(frame.cloud.height)*frame.cloud.width*frame.cloud.point_step;
  if(bytes>remaining(in)) throw std::runtime_error("Error reading the next point cloud.");
  frame.storage.resize(bytes/4);
  read_exact(in,frame.storage.data(),bytes,"Error reading the next point cloud.");
  frame.cloud.data=frame.storage.data();
  read_exact(in,frame.extrinsic.data,sizeof(frame.extrinsic.data),"Error reading the next extrinsic matrix.");
  read_exact(in,frame.camera.data,sizeof(frame.camera.data),"Error reading the next camera matrix.");
  read_exact(in,frame.distortion.data,sizeof(frame.distortion.data),"Error reading the next set of distance coefficients.");
  read_exact(in,&frame.size.width,4,"Error reading the next image size.");
  read_exact(in,&frame.size.height,4,"Error reading the next image size.");
  image_elements(frame.size.width,frame.size.height);
  for(const auto& row:frame.extrinsic.data) for(double v:row)
    if(!std::isfinite(v)) throw std::runtime_error("Nonfinite extrinsic matrix.");
  for(const auto& row:frame.camera.data) for(double v:row)
    if(!std::isfinite(v)) throw std::runtime_error("Nonfinite camera matrix.");
  for(double v:frame.distortion.data)
    if(!std::isfinite(v)) throw std::runtime_error("Nonfinite distance coefficient.");
  return frame;
}
Image read_image(std::istream& in) {
  Image image;
  read_exact(in,&image.width,4,"Error reading the next reference image.");
  read_exact(in,&image.height,4,"Error reading the next reference image.");
  read_exact(in,&image.max_y,4,"Error reading the next reference image.");
  read_exact(in,&image.min_y,4,"Error reading the next reference image.");
  const size_t n=image_elements(image.width,image.height);
  if(n*16>remaining(in)) throw std::runtime_error("Error reading the next reference image.");
  std::vector<float> interleaved(n*4);
  read_exact(in,interleaved.data(),n*16,"Error reading the next reference image.");
  image.intensity.resize(n); image.distance.resize(n);
  image.min_height.resize(n); image.max_height.resize(n);
  for(size_t i=0;i<n;++i) {
    image.intensity[i]=interleaved[4*i]; image.distance[i]=interleaved[4*i+1];
    image.min_height[i]=interleaved[4*i+2]; image.max_height[i]=interleaved[4*i+3];
  }
  return image;
}
bool compare_image(const Image& actual,const Image& expected,double& max_delta) {
  if(actual.width!=expected.width || actual.height!=expected.height) return false;
  bool correct=actual.min_y==expected.min_y && actual.max_y==expected.max_y;
  const std::vector<float>* a[]={&actual.intensity,&actual.distance,&actual.min_height,&actual.max_height};
  const std::vector<float>* b[]={&expected.intensity,&expected.distance,&expected.min_height,&expected.max_height};
  for(int c=0;c<4;++c) for(size_t i=0;i<a[c]->size();++i) {
    if(!std::isfinite((*a[c])[i]) || !std::isfinite((*b[c])[i])) {
      max_delta=INFINITY; correct=false;continue;
    }
    const double delta=std::fabs((*a[c])[i]-(*b[c])[i]);
    if(delta>max_delta) max_delta=delta;
  }
  return correct && max_delta<=0.001;
}
