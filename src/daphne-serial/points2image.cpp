// Authentic Autoware/Daphne points2image, source arithmetic preserved.
// Florian Stock (TU Darmstadt 2018), Apache-2.0; Autoware BSD license retained.
#include "points2image.hpp"
#include <cmath>
#include <climits>

Image pointcloud2_to_image(const Frame& frame) {
  const auto& pointcloud2=frame.cloud;
  const auto& cameraExtrinsicMat=frame.extrinsic;
  const auto& cameraMat=frame.camera;
  const auto& distCoeff=frame.distortion;
  const int w=frame.size.width,h=frame.size.height;
  Image msg;
  msg.width=w;msg.height=h;msg.max_y=-1;msg.min_y=h;
  const size_t n=static_cast<size_t>(w)*h;
  msg.intensity.assign(n,0);msg.distance.assign(n,0);
  msg.min_height.assign(n,0);msg.max_height.assign(n,0);

  Mat33 invR;
  for(int row=0;row<3;++row) for(int col=0;col<3;++col)
    invR.data[row][col]=cameraExtrinsicMat.data[col][row];
  Mat13 invT;
  for(int row=0;row<3;++row) {
    invT.data[row]=0.0;
    for(int col=0;col<3;++col)
      invT.data[row]-=invR.data[row][col]*cameraExtrinsicMat.data[col][3];
  }
  for(int y=0;y<pointcloud2.height;++y) for(int x=0;x<pointcloud2.width;++x) {
    const float* fp=frame.storage.data()+
      (static_cast<size_t>(y)*pointcloud2.width+x)*(pointcloud2.point_step/4);
    if(!std::isfinite(fp[0]) || !std::isfinite(fp[1]) ||
       !std::isfinite(fp[2]) || !std::isfinite(fp[4])) continue;
    const double intensity=fp[4];
    Mat13 point,point2;
    point2.data[0]=double(fp[0]);point2.data[1]=double(fp[1]);point2.data[2]=double(fp[2]);
    for(int row=0;row<3;++row) {
      point.data[row]=invT.data[row];
      for(int col=0;col<3;++col) point.data[row]+=point2.data[col]*invR.data[row][col];
    }
    if(point.data[2]<=2.5) continue;
    const double tmpx=point.data[0]/point.data[2],tmpy=point.data[1]/point.data[2];
    const double r2=tmpx*tmpx+tmpy*tmpy;
    const double tmpdist=1.0+distCoeff.data[0]*r2+distCoeff.data[1]*r2*r2
      +distCoeff.data[4]*r2*r2*r2;
    Point2d imagepoint;
    imagepoint.x=tmpx*tmpdist+2.0*distCoeff.data[2]*tmpx*tmpy
      +distCoeff.data[3]*(r2+2.0*tmpx*tmpx);
    imagepoint.y=tmpy*tmpdist+distCoeff.data[2]*(r2+2.0*tmpy*tmpy)
      +2.0*distCoeff.data[3]*tmpx*tmpy;
    imagepoint.x=cameraMat.data[0][0]*imagepoint.x+cameraMat.data[0][2];
    imagepoint.y=cameraMat.data[1][1]*imagepoint.y+cameraMat.data[1][2];
    const double ux=imagepoint.x+0.5,uy=imagepoint.y+0.5;
    if(!std::isfinite(ux) || !std::isfinite(uy) || ux<INT_MIN || ux>INT_MAX || uy<INT_MIN || uy>INT_MAX) continue;
    const int px=int(ux),py=int(uy);
    if(0<=px && px<w && 0<=py && py<h) {
      const size_t pid=static_cast<size_t>(py)*w+px;
      const float cm=static_cast<float>(point.data[2]*100.0);
      if(msg.distance[pid]==0 || msg.distance[pid]>=cm) {
        // Primary CPU source defines maximum intensity for equal stored depth.
        if((msg.distance[pid]==cm && msg.intensity[pid]<float(intensity)) ||
           msg.distance[pid]>cm || msg.distance[pid]==0) msg.intensity[pid]=float(intensity);
        msg.distance[pid]=cm;msg.min_height[pid]=-1.25f;msg.max_height[pid]=0;
        msg.max_y=py>msg.max_y ? py:msg.max_y;
        msg.min_y=py<msg.min_y ? py:msg.min_y;
      }
    }
  }
  return msg;
}
