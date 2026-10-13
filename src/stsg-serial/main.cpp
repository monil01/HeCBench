#include "Filter.h"
#include "Raster.h"
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>

int main(int argc,char** argv) {
  using namespace std;
  if(argc!=2) {cout<<"No parameter file!"<<endl; return 1;}
  ifstream parameter(argv[1]);
  if(!parameter) {cout<<"Can't open parameter file!"<<endl; return 1;}
  try {
    vector<int> years;
    string ndvi_path,qa_path,output_path,line;
    float cosyear=0.90f,sampcorr=0.9f;
    int win_year=2,win=10,snow_address=1;
    while(getline(parameter,line)) {
      if(line.substr(0,2)=="//" || line.empty()) continue;
      line.erase(remove_if(line.begin(),line.end(),[](unsigned char c){return isspace(c);}),line.end());
      size_t eq=line.find('='); if(eq==string::npos) continue;
      string key=line.substr(0,eq),value=line.substr(eq+1);
      if(key=="Years") {replace(value.begin(),value.end(),',',' '); istringstream s(value); int y; while(s>>y)years.push_back(y);}
      else if(key=="NDVI_path")ndvi_path=value;
      else if(key=="Reliability_path")qa_path=value;
      else if(key=="STSG_Test_path")output_path=value; // Original benchmark emits checksum, no TIFF output.
      else if(key=="cosyear")cosyear=stof(value);
      else if(key=="sampcorr")sampcorr=stof(value);
      else if(key=="win_year")win_year=stoi(value);
      else if(key=="win")win=stoi(value);
      else if(key=="snow_address")snow_address=stoi(value);
    }
    if(years.size()<2 || ndvi_path.empty() || qa_path.empty() || win<0 || win>100 || win_year<0)
      throw runtime_error("Invalid STSG parameters");
    const int nyears=years.size();
    vector<unique_ptr<Raster>> ndvi,qa;
    for(int year:years) {
      ndvi.emplace_back(new Raster(ndvi_path+to_string(year)));
      qa.emplace_back(new Raster(qa_path+to_string(year)));
    }
    const int nx=ndvi[0]->width,ny=ndvi[0]->height,nb=ndvi[0]->bands;
    if(nb<6) throw runtime_error("STSG needs at least six bands for snow and reference tests");
    for(int y=0;y<nyears;++y) {
      if(ndvi[y]->width!=nx || ndvi[y]->height!=ny || ndvi[y]->bands!=nb || ndvi[y]->bits!=16 ||
         qa[y]->width!=nx || qa[y]->height!=ny || qa[y]->bands!=nb || qa[y]->bits!=8)
        throw runtime_error("Mismatched NDVI/QA dimensions or sample types");
    }
    // Preserve the original 4 GiB chunk policy, independent of host RAM size.
    const size_t memory=4ULL*1024*1024*1024;
    cout<<"Device name:Serial CPU"<<endl;
    cout<<"Device global memory used: "<<memory/1024/1024<<" MB"<<endl;
    cout<<"Execution start "<<endl;
    const size_t area=size_t(2*win+1)*(2*win+1);
    const size_t per_y=size_t(nx)*nb*(nyears*sizeof(short)+nyears*sizeof(unsigned char)+2*nyears*sizeof(float)+sizeof(int)+sizeof(float)+nyears*sizeof(float))+
      size_t(nx)*area*(7*sizeof(float)+3*sizeof(int));
    const size_t out_count=size_t(nx)*ny*nb*nyears;
    const size_t overhead=size_t(2*win)*nx*nb*(nyears*sizeof(short)+nyears*sizeof(unsigned char)+2*nyears*sizeof(float)+sizeof(float))+out_count*sizeof(float);
    if(memory<=overhead) {cout<<"Size of vector_out is larger than total device global memory. Exit!"<<endl; return 1;}
    size_t step=(memory-overhead)/per_y;
    if(step==0)throw runtime_error("Insufficient chunk memory");
    int loops=1;
    if(step<size_t(ny)){loops=ny/step+1;step=ny/loops+1;}
    vector<float> output(out_count,0);
    const size_t res_stride=4*max(area,size_t(2*nb+8));
    const size_t index_stride=2*area+max(area,size_t(2*nb));
    const size_t reference_stride=max(size_t((nyears+1)*nyears),size_t(nyears+2+nyears*nb));
    vector<float> carry(size_t(win)*nx*res_stride,0);
    int last_dn=0;
    cout<<"Number of loops: "<<loops<<endl;
    for(int loop=1,start=0;loop<=loops && start<ny;++loop,start+=step) {
      cout<<"Loop "<<loop<<endl;
      if(loop==loops)step=ny-start;
      int up=min(win,start),dn=min(win,ny-int(step)-start),height=step+up+dn;
      size_t pixels=size_t(nx)*height,core=size_t(nx)*step,count=pixels*nb*nyears;
      vector<short> raw_ndvi(count); vector<unsigned char> raw_qa(count);
      for(int y=0;y<nyears;++y) {
        ndvi[y]->window(start-up,height,raw_ndvi.data()+y*pixels*nb);
        qa[y]->window(start-up,height,raw_qa.data()+y*pixels*nb);
      }
      vector<float> values(count,0),quality(count,0),reference(pixels*nb,0);
      vector<float> scratch(max(pixels*reference_stride,core*area*3),0),input(core*nb,0);
      vector<int> ref_indices(pixels*nb,0),indices(core*index_stride,0);
      vector<float> res(size_t(step+dn)*nx*res_stride,0);
      copy(carry.begin(),carry.begin()+size_t(last_dn)*nx*res_stride,res.begin());
      auto begin=chrono::steady_clock::now();
      for(int j=0;j<height;++j)for(int i=0;i<nx;++i)
        Short_to_Float(raw_ndvi.data(),raw_qa.data(),nx,height,nb,nyears,values.data(),quality.data(),i,j);
      for(int j=0;j<height;++j)for(int i=0;i<nx;++i)
        Generate_NDVI_reference(cosyear,win_year,values.data(),quality.data(),nx,height,nb,nyears,reference.data(),scratch.data(),ref_indices.data(),i,j);
      fill(scratch.begin(),scratch.end(),0);
      for(int j=0;j<int(step);++j)for(int i=0;i<nx;++i)
        Compute_d_res(values.data(),quality.data(),reference.data(),start,ny,up,dn,nx,height,nb,nyears,win,res.data(),i,j);
      for(int j=0;j<int(step);++j)for(int i=0;i<nx;++i)
        STSG_filter(values.data(),quality.data(),reference.data(),start,ny,up,dn,nx,step,nb,nyears,win,sampcorr,snow_address,output.data(),input.data(),res.data(),scratch.data(),indices.data(),i,j);
      auto end=chrono::steady_clock::now();
      auto time=chrono::duration_cast<chrono::nanoseconds>(end-begin).count();
      cout<<"Total kernel time: "<<time*1e-9f<<" s"<<endl;
      fill(carry.begin(),carry.end(),0);
      // If dn==0 the original forms a possibly negative address but copies zero bytes.
      if(dn)copy(res.begin()+size_t(step+dn-win)*nx*res_stride,res.begin()+size_t(step+dn-win+dn)*nx*res_stride,carry.begin());
      last_dn=dn;
    }
    long cnt=0; double sum=0;
    for(float value:output)if(value<1.f || value>0.f){sum+=value;++cnt;}
    cout<<"Checksum: "<<sum<<" "<<cnt<<" "<<sum/cnt<<endl;
    return 0;
  } catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
