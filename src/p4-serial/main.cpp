/*
 * SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstring>
#include <vector>
#include <string>
#include "kernel.h"
#include "params.h"
#include "reference.h"




static void save(const char* directory,const char* name,const void* data,size_t bytes) {
  if(!directory) return;
  const std::string path=std::string(directory)+"/"+name;
  FILE* fp=fopen(path.c_str(),"wb");if(!fp){fprintf(stderr,"evidence open failed\n");exit(3);}
  bool ok=fwrite(data,1,bytes,fp)==bytes;
  if(fclose(fp)!=0 || !ok){fprintf(stderr,"evidence write failed\n");exit(3);}
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  errno=0;char* end=nullptr;long parsed=strtol(argv[1],&end,10);
  if(errno || end==argv[1] || *end || parsed<=0 || parsed>INT_MAX) {
    fprintf(stderr,"repeat must be a positive signed integer\n");return 1;
  }
  const int repeat=static_cast<int>(parsed);

  Params p;  // constant values defined in params.h
  const float min_x_range = p.min_x_range;
  const float max_x_range = p.max_x_range;
  const float min_y_range = p.min_y_range;
  const float max_y_range = p.max_y_range;
  const int feature_x_size = p.feature_x_size;
  const int feature_y_size = p.feature_y_size;
  const int num_anchors = p.num_anchors;
  const int num_classes = p.num_classes;
  const int num_box_values = p.num_box_values;
  const float score_thresh = p.score_thresh;
  const float dir_offset = p.dir_offset;
  const int num_dir_bins = p.num_dir_bins;
  
  const int feature_size = feature_x_size * feature_y_size;
  const int feature_anchor_size = feature_size * num_anchors;
  const int cls_size = feature_anchor_size * num_classes;
  const int box_size = feature_anchor_size * num_box_values;
  const int dir_cls_size = feature_anchor_size * num_dir_bins;
  const int bndbox_size = feature_anchor_size * 9;

  const int cls_size_byte = cls_size * sizeof(float);
  const int box_size_byte = box_size * sizeof(float);
  const int dir_cls_size_byte = dir_cls_size * sizeof(float);
  const int bndbox_size_byte = bndbox_size * sizeof(float);
  const int score_size_byte = feature_anchor_size * sizeof(float);

  // input of the post-process kernel
  float *cls_input = (float*) malloc (cls_size_byte);
  float *box_input = (float*) malloc (box_size_byte);
  float *work_box = (float*) malloc (box_size_byte);
  float *dir_cls_input = (float*) malloc (dir_cls_size_byte);

  // output of the post-process kernel
  float *bndbox_output = (float*) malloc (bndbox_size_byte);
  float *score_output = (float*) malloc (score_size_byte);

  if(!cls_input || !box_input || !work_box || !dir_cls_input || !bndbox_output || !score_output) {
    free(cls_input);free(box_input);free(work_box);free(dir_cls_input);free(bndbox_output);free(score_output);return 2;
  }
  const char* evidence=getenv("P4_EVIDENCE_DIR");
  std::vector<int> selected;
  for(int i=0;i<repeat;++i) {
    const int step=i+1;
    if(step==1 || step==2 || step==repeat/2 || step==repeat) selected.push_back(step);
  }
  const size_t record_floats=static_cast<size_t>(bndbox_size)+feature_anchor_size+box_size;
  std::vector<float> snapshots(evidence ? selected.size()*record_floats:0);
  std::vector<int> counters(evidence ? repeat:0);
  size_t next_snapshot=0;
  const float *anchors = p.anchors;
  const float *anchor_bottom_heights = p.anchor_bottom_heights;
  int object_counter[1];

  // random values
  srand(123);
  for (int i = 0; i < cls_size; i++)  cls_input[i] = rand() / (float)RAND_MAX;
  for (int i = 0; i < box_size; i++)  box_input[i] = rand() / (float)RAND_MAX;
  for (int i = 0; i < dir_cls_size; i++)  dir_cls_input[i] = rand() / (float)RAND_MAX;
  
  {
     
    double time = 0.0;

    for (int i = 0; i < repeat; i++) {
      // Original OMP target-update and CUDA H2D reset from immutable host seed.
      // Copy is OUTSIDE the original timed kernel, not an invented finite fix.
      memcpy(work_box,box_input,box_size_byte);

      object_counter[0] = 0;

      auto start = std::chrono::steady_clock::now();

          postprocess(cls_input,
                      work_box,
                      dir_cls_input,
                      anchors,
                      anchor_bottom_heights,
                      bndbox_output,
                      score_output,
                      object_counter,
                      min_x_range,
                      max_x_range,
                      min_y_range,
                      max_y_range,
                      feature_x_size,
                      feature_y_size,
                      num_anchors,
                      num_classes,
                      num_box_values,
                      score_thresh,
                      dir_offset);

      auto end = std::chrono::steady_clock::now();
      time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      if(evidence) {
        counters[i]=object_counter[0];
        if(next_snapshot<selected.size() && i+1==selected[next_snapshot]) {
          float* target=snapshots.data()+next_snapshot*record_floats;
          memcpy(target,bndbox_output,bndbox_size_byte);
          memcpy(target+bndbox_size,score_output,score_size_byte);
          memcpy(target+bndbox_size+feature_anchor_size,work_box,box_size_byte);
          ++next_snapshot;
        }
      }
    }

    printf("Average execution time of postprocess kernel: %f (us)\n", (time * 1e-3f) / repeat);

  }

  if(evidence) {
    save(evidence,"classes.bin",cls_input,cls_size_byte);
    save(evidence,"seed-boxes.bin",box_input,box_size_byte);
    save(evidence,"directions.bin",dir_cls_input,dir_cls_size_byte);
    save(evidence,"decoded-boxes.bin",work_box,box_size_byte);
    save(evidence,"records.bin",bndbox_output,object_counter[0]*9*sizeof(float));
    save(evidence,"scores.bin",score_output,object_counter[0]*sizeof(float));
    save(evidence,"counters.bin",counters.data(),counters.size()*sizeof(int));
    for(size_t i=0;i<selected.size();++i) {
      const std::string name="rep-"+std::to_string(selected[i])+".bin";
      save(evidence,name.c_str(),snapshots.data()+i*record_floats,record_floats*sizeof(float));
    }
    const std::string counts="{\"repetitions\":"+std::to_string(repeat)+",\"feature_x\":"+std::to_string(feature_x_size)+",\"feature_y\":"+std::to_string(feature_y_size)+",\"teams\":"+std::to_string(feature_size)+",\"lanes\":"+std::to_string(num_anchors)+",\"selected\":"+std::to_string(object_counter[0])+",\"seed\":123,\"warmups\":0,\"snapshot_count\":"+std::to_string(selected.size())+"}\n";
    save(evidence,"counts.json",counts.data(),counts.size());
  }

  verify (object_counter[0],
          cls_input,
          box_input,
          dir_cls_input,
          p.anchors,
          p.anchor_bottom_heights,
          bndbox_output,
          score_output,
          min_x_range,
          max_x_range,
          min_y_range,
          max_y_range,
          feature_size,
          feature_x_size,
          feature_y_size,
          num_anchors,
          num_classes,
          num_box_values,
          score_thresh,
          dir_offset);

  save(evidence,"host-boxes-after-verify.bin",box_input,box_size_byte);
  free(work_box);
  free(cls_input);
  free(box_input);
  free(dir_cls_input);
  free(bndbox_output);
  free(score_output);

  return 0;
}
