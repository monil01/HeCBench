// Host adaptation of the original OMP pixel expressions.
// The expression block below is verbatim from src/debayer-omp/kernel.h.
// Only tile scheduling and the channel-store wrapper are scalar host plumbing.
#include <cstdio>
#include <cstdlib>
#include <climits>
#include "util.h"
#include "image.h"

void source_cpu(unsigned height, unsigned width, const uchar *input_image_p,
                unsigned input_image_pitch, uchar *out,
                unsigned output_pitch, int bayer_pattern)
{
    for (unsigned by=0; by<height; by+=tile_rows)
        for (unsigned bx=0; bx<width; bx+=tile_cols) {
            int apron[apron_rows * apron_cols];
            for (unsigned row=0; row<apron_rows; ++row)
                for (unsigned col=0; col<apron_cols; ++col) {
                    const int y=(int)(by+row)-2, x=(int)(bx+col)-2;
                    apron[row*apron_cols+col] =
                        (y>(int)height+1 || x>(int)width+1) ? 0 :
                        image_tex2D(uchar,input_image_p,height,width,
                                    input_image_pitch,y,x,ADDRESS_REFLECT_BORDER_EXCLUSIVE);
                }
            for (unsigned g_r=by; g_r<by+tile_rows && g_r<height; ++g_r)
                for (unsigned g_c=bx; g_c<bx+tile_cols && g_c<width; ++g_c) {
                    const unsigned a_c=g_c-bx+2, a_r=g_r-by+2;
  //note the following formulas are col, row convention and uses i,j - this is done to preserve readability with the originating paper
  const uint i = a_c;
  const uint j = a_r;
#define F(_i, _j) apron_pixel((_j), (_i))

  const int Fij = F(i,j);
  //symmetric 4,2,-1 response - cross
  const int R1 = (4*F(i, j) + 2*(F(i-1,j) + F(i,j-1) + F(i+1,j) + F(i,j+1)) - 
                    F(i-2,j) - F(i+2,j) - F(i,j-2) - F(i,j+2)) / 8;

  //left-right symmetric response - with .5,1,4,5 - theta
  const int R2 = (
      8*(F(i-1,j) + F(i+1,j)) +10*F(i,j) + F(i,j-2) + F(i,j+2)
      - 2*((F(i-1,j-1) + F(i+1,j-1) + F(i-1,j+1) + F(i+1,j+1)) + F(i-2,j) + F(i+2,j))) / 16;

  //top-bottom symmetric response - with .5,1,4,5 - phi
  const int R3 = (
      8*(F(i,j-1) + F(i,j+1)) +10*F(i,j) + F(i-2,j) + F(i+2,j)
      - 2*((F(i-1,j-1) + F(i+1,j-1) + F(i-1,j+1) + F(i+1,j+1)) + F(i,j-2) + F(i,j+2))) / 16;
  //symmetric 3/2s response - checker
  const int R4 = (
      12*F(i,j) - 3*(F(i-2,j) + F(i+2,j) + F(i,j-2) + F(i,j+2))
      + 4*(F(i-1,j-1) + F(i+1,j-1) + F(i-1,j+1) + F(i+1,j+1))) / 16;

  const int G_at_red_or_blue = R1;
  const int R_at_G_in_red = R2;
  const int B_at_G_in_blue = R2;
  const int R_at_G_in_blue = R3;
  const int B_at_G_in_red = R3;
  const int R_at_B = R4;
  const int B_at_R = R4;

#undef F
#undef j
#undef i
  //RGGB -> RedXY = (0, 0), GreenXY1 = (1, 0), GreenXY2 = (0, 1), BlueXY = (1, 1)
  //GRBG -> RedXY = (1, 0), GreenXY1 = (0, 0), GreenXY2 = (1, 1), BlueXY = (0, 1)
  //GBRG -> RedXY = (0, 1), GreenXY1 = (0, 0), GreenXY2 = (1, 1), BlueXY = (1, 0)
  //BGGR -> RedXY = (1, 1), GreenXY1 = (1, 0), GreenXY2 = (0, 1), BlueXY = (0, 0)
  const int r_mod_2 = g_r & 1;
  const int c_mod_2 = g_c & 1;
#define is_rggb (bayer_pattern == RGGB)
#define is_grbg (bayer_pattern == GRBG)
#define is_gbrg (bayer_pattern == GBRG)
#define is_bggr (bayer_pattern == BGGR)

  const int red_col = is_grbg | is_bggr;
  const int red_row = is_gbrg | is_bggr;
  const int blue_col = 1 - red_col;
  const int blue_row = 1 - red_row;

  const int in_red_row = r_mod_2 == red_row;
  const int in_blue_row = r_mod_2 == blue_row;
  const int is_red_pixel = (r_mod_2 == red_row) & (c_mod_2 == red_col);
  const int is_blue_pixel = (r_mod_2 == blue_row) & (c_mod_2 == blue_col);
  const int is_green_pixel = !(is_red_pixel | is_blue_pixel);
  assert(is_green_pixel + is_blue_pixel + is_red_pixel == 1);
  assert(in_red_row + in_blue_row == 1);

  //at R locations: R is original
  //at B locations it is the 3/2s symmetric response
  //at G in red rows it is the left-right symmmetric with 4s
  //at G in blue rows it is the top-bottom symmetric with 4s
  const RGBPixelBaseT R = output_pixel_cast(
      Fij * is_red_pixel +
      R_at_B * is_blue_pixel +
      R_at_G_in_red * (is_green_pixel & in_red_row) +
      R_at_G_in_blue * (is_green_pixel & in_blue_row)
      );
  //at B locations: B is original
  //at R locations it is the 3/2s symmetric response
  //at G in red rows it is the top-bottom symmmetric with 4s
  //at G in blue rows it is the left-right symmetric with 4s
  const RGBPixelBaseT B = output_pixel_cast(
      Fij * is_blue_pixel +
      B_at_R * is_red_pixel +
      B_at_G_in_red * (is_green_pixel & in_red_row) +
      B_at_G_in_blue * (is_green_pixel & in_blue_row)
      );
  //at G locations: G is original
  //at R locations: symmetric 4,2,-1
  //at B locations: symmetric 4,2,-1
  const RGBPixelBaseT G = output_pixel_cast(Fij * is_green_pixel + G_at_red_or_blue * (!is_green_pixel));


                    out[(size_t)g_r*output_pitch+4*g_c] = R;
                    out[(size_t)g_r*output_pitch+4*g_c+1] = G;
                    out[(size_t)g_r*output_pitch+4*g_c+2] = B;
#if OUTPUT_CHANNELS == 4
                    out[(size_t)g_r*output_pitch+4*g_c+3] = ALPHA_VALUE;
#endif
                }
        }
}
