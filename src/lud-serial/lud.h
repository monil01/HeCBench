#ifndef LUD_SERIAL_H
#define LUD_SERIAL_H
void lud_diagonal(float *,int,int);
void lud_perimeter(float *,int,int);
void lud_internal(float *,int,int);
void lud_serial(float *,int);
bool lud_reconstruct(const float *,const float *,int,bool);
void write_lud_matrix(const char *,const float *,int);
#endif
