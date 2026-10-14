// Authentic Daphne/Autoware data types, adapted to owned C++ storage.
// Florian Stock (TU Darmstadt, 2018), Apache-2.0; see LICENSE.* files.
#ifndef DAPHNE_POINTS2IMAGE_HPP
#define DAPHNE_POINTS2IMAGE_HPP
#include <cstdint>
#include <istream>
#include <vector>

struct Mat44 { double data[4][4]; };
struct Mat33 { double data[3][3]; };
struct Mat13 { double data[3]; };
struct Vec5 { double data[5]; };
struct Point2d { double x,y; };
struct ImageSize { int32_t width,height; };
struct PointCloud2 { int32_t height,width,point_step; float* data; };
// Original raw type used only by the literal primary CPU-reference harness.
struct PointsImage {
  float *intensity,*distance,*min_height,*max_height;
  int32_t max_y,min_y,image_height,image_width;
};
struct Frame {
  PointCloud2 cloud{};
  std::vector<float> storage;
  Mat44 extrinsic{};
  Mat33 camera{};
  Vec5 distortion{};
  ImageSize size{};
};
struct Image {
  int32_t width=0,height=0,max_y=-1,min_y=0;
  std::vector<float> intensity,distance,min_height,max_height;
};

int read_case_count(std::istream& input);
Frame read_frame(std::istream& input);
Image read_image(std::istream& input);
Image pointcloud2_to_image(const Frame& frame);
bool compare_image(const Image& actual,const Image& expected,double& max_delta);
#endif
