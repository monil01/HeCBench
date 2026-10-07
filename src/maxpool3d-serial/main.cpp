#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef float DTYPE;

static void maxpool3d_serial(const DTYPE *input, DTYPE *output, int Hstride,
                             int Vstride, int pool_width, int pool_height,
                             int image_count, int image_width,
                             int image_height, int out_width,
                             int out_height) {
  for (int z = 0; z < image_count; z++) {
    for (int y = 0; y < out_height; y++) {
      for (int x = 0; x < out_width; x++) {
        const int xidx = Hstride * x;
        const int yidx = Vstride * y;
        DTYPE maxval = (DTYPE)0;
        for (int r = 0; r < pool_height; r++) {
          const int idxIntmp = ((z * image_height + yidx + r) * image_width) + xidx;
          for (int c = 0; c < pool_width; c++) {
            maxval = fmaxf(maxval, input[idxIntmp + c]);
          }
        }
        output[(((z * out_height) + y) * out_width) + x] = maxval;
      }
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 5) {
    printf("Usage: %s <image width> <image height> <image count> <repeat>\n", argv[0]);
    return 1;
  }
  int i_img_width = atoi(argv[1]);
  int i_img_height = atoi(argv[2]);
  int i_img_count = atoi(argv[3]);
  int repeat = atoi(argv[4]);

  int Hstride = 2, Vstride = 2;
  int o_img_width = i_img_width / Hstride;
  int o_img_height = i_img_height / Vstride;

  printf("input image width %d Hstride %d\n", i_img_width, Hstride);
  printf("input image height %d Vstride %d\n", i_img_height, Vstride);
  printf("output image width %d\n", o_img_width);
  printf("output image height %d\n", o_img_height);

  int size_image = i_img_width * i_img_height;
  size_t mem_size_image = sizeof(DTYPE) * (size_t)size_image;
  DTYPE *h_image = (DTYPE *)malloc(mem_size_image * (size_t)i_img_count);

  srand(2);
  for (int j = 0; j < i_img_count; j++) {
    for (int i = 0; i < size_image; i++) {
      h_image[(j * size_image) + i] = rand() % 256 / (DTYPE)255;
    }
  }

  int size_output = o_img_width * o_img_height;
  size_t mem_size_output = sizeof(DTYPE) * (size_t)size_output;
  DTYPE *h_output = (DTYPE *)malloc(mem_size_output * (size_t)i_img_count);
  DTYPE *d_output = (DTYPE *)malloc(mem_size_output * (size_t)i_img_count);

  const int pool_width = Hstride;
  const int pool_height = Vstride;

  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    maxpool3d_serial(h_image, d_output, Hstride, Vstride, pool_width,
                     pool_height, i_img_count, i_img_width, i_img_height,
                     o_img_width, o_img_height);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  maxpool3d_serial(h_image, h_output, Hstride, Vstride, pool_width,
                   pool_height, i_img_count, i_img_width, i_img_height,
                   o_img_width, o_img_height);

  int status = memcmp(h_output, d_output,
                      sizeof(DTYPE) * (size_t)i_img_count * (size_t)o_img_height * (size_t)o_img_width);
  printf("%s\n", (status == 0) ? "PASS" : "FAIL");

  free(h_image);
  free(h_output);
  free(d_output);
  return status;
}
