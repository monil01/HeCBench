/*
 *  TU Eindhoven
 *  Eindhoven, The Netherlands
 *
 *  Name            :   image.c
 *
 *  Author          :   Francesco Comaschi (f.comaschi@tue.nl)
 *
 *  Date            :   November 12, 2012
 *
 *  Function        :   Functions to manage .pgm images and integral images
 *
 *  History         :
 *      12-11-12    :   Initial version.
 *
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the
 * Free Software Foundation.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program;  If not, see <http://www.gnu.org/licenses/>
 *
 * In other words, you are welcome to use, share and improve this program.
 * You are forbidden to forbid anyone else to use, share and improve
 * what you give them.   Happy coding!
 */

#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include "image.h"
#include "stdio-wrapper.h"

char* strrev(char* str)
{
  char *p1, *p2;
  if (!str || !*str)
    return str;
  for (p1 = str, p2 = str + strlen(str) - 1; p2 > p1; ++p1, --p2)
  {
    *p1 ^= *p2;
    *p2 ^= *p1;
    *p1 ^= *p2;
  }
  return str;
}

//int chartoi(const char *string)
//{
//  int i;
//  i=0;
//  while(*string)
//  {
//    // i<<3 is equivalent of multiplying by 2*2*2 or 8
//    // so i<<3 + i<<1 means multiply by 10
//    i=(i<<3) + (i<<1) + (*string - '0');
//    string++;
//
//    // Dont increment i!
//
//  }
//  return(i);
//}

int myatoi (char* string)
{
  int sign = 1;
  // how many characters in the string
  int length = strlen(string);
  int i = 0;
  int number = 0;

  // handle sign
  if (string[0] == '-')
  {
    sign = -1;
    i++;
  }

  //  for (i; i < length; i++)
  while(i < length)
  {
    // handle the decimal place if there is one
    if (string[i] == '.')
      break;
    number = number * 10 + (string[i]- 48);
    i++;
  }

  number *= sign;

  return number;
}

void itochar(int x, char* szBuffer, int radix)
{
  int i = 0, n, xx;
  n = x;
  while (n > 0)
  {
    xx = n%radix;
    n = n/radix;
    szBuffer[i++] = '0' + xx;
  }
  szBuffer[i] = '\0';
  strrev(szBuffer);
}


static bool pgm_token(FILE* f, char* token) {
  int ch;
  do {
    ch = fgetc(f);
    if (ch == '#') { while (ch != '\n' && ch != EOF) ch = fgetc(f); }
  } while (ch != EOF && isspace(static_cast<unsigned char>(ch)));
  if (ch == EOF) return false;
  size_t length = 0;
  do {
    if (length == 63) return false;
    token[length++] = static_cast<char>(ch);
    ch = fgetc(f);
  } while (ch != EOF && !isspace(static_cast<unsigned char>(ch)));
  token[length] = 0;
  if (ch == '\r') { int next=fgetc(f); if(next!='\n'&&next!=EOF)ungetc(next,f); }
  return ch != EOF;
}
static bool positive_number(FILE* f,int* value) {
  char token[64];if(!pgm_token(f,token))return false;
  errno=0;char* end;long v=strtol(token,&end,10);
  if(errno||*end||v<=0||v>32767)return false;
  *value=static_cast<int>(v);return true;
}
int readPgm(char *fileName, MyImage *image) {
  *image = {};
  FILE* f=fopen(fileName,"rb");
  if(!f){printf("ERROR: Unable to open file %s\n\n",fileName);return -1;}
  printf("\nReading image file: %s\n",fileName);
  char token[64];
  int w,h,maxgrey;
  if(!pgm_token(f,token)||strcmp(token,"P5")||!positive_number(f,&w)||
      !positive_number(f,&h)||!positive_number(f,&maxgrey)||maxgrey>255) {
    fprintf(stderr,"ERROR: Invalid raw PGM header\n");fclose(f);return -1;
  }
  const size_t count=static_cast<size_t>(w)*h;
  long position=ftell(f);
  if(position<0||fseek(f,0,SEEK_END)||ftell(f)-position<static_cast<long>(count)||
      fseek(f,position,SEEK_SET)) {
    fprintf(stderr,"ERROR: Truncated PGM pixels\n");fclose(f);return -1;
  }
  auto* pixels=static_cast<unsigned char*>(malloc(count));
  if(!pixels){fclose(f);return -1;}
  if(fread(pixels,1,count,f)!=count){free(pixels);fclose(f);return -1;}
  fclose(f);
  image->width=w;image->height=h;image->maxgrey=maxgrey;image->data=pixels;image->flag=1;
  return 0;
}
int writePgm(char *fileName, MyImage *image) {
  if(!image->flag)return -1;
  FILE* f=fopen(fileName,"wb");
  if(!f){printf("Unable to open file %s\n",fileName);return -1;}
  bool ok=fprintf(f,"P5\n%d %d\n%d\n",image->width,image->height,image->maxgrey)>0;
  size_t count=static_cast<size_t>(image->width)*image->height;
  ok=ok&&fwrite(image->data,1,count,f)==count;
  return fclose(f)==0&&ok?0:-1;
}

void createImage(int width, int height, MyImage *image)
{
  image->width = width;
  image->height = height;
  image->flag = 1;
  image->data = (unsigned char *)malloc(static_cast<size_t>(height)*width);
  if (!image->data) { fprintf(stderr, "Image allocation failed\n"); exit(EXIT_FAILURE); }
}

void createSumImage(int width, int height, MyIntImage *image)
{
  image->width = width;
  image->height = height;
  image->flag = 1;
  image->data = (int *)calloc(static_cast<size_t>(height + 1) * (width + 1), sizeof(int));
  if (!image->data) { fprintf(stderr, "Integral allocation failed\n"); exit(EXIT_FAILURE); }
}

int freeImage(MyImage* image)
{
  if (image->flag == 0)
  {
    printf("no image to delete\n");
    return -1;
  }
  else
  {
    free(image->data); image->data = nullptr; image->flag = 0;
    return 0;
  }
}

int freeSumImage(MyIntImage* image)
{
  if (image->flag == 0)
  {
    printf("no image to delete\n");
    return -1;
  }
  else
  {
    free(image->data); image->data = nullptr; image->flag = 0;
    return 0;
  }
}

void setImage(int width, int height, MyImage *image)
{
  image->width = width;
  image->height = height;
}

void setSumImage(int width, int height, MyIntImage *image)
{
  image->width = width;
  image->height = height;
}
