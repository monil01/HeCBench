#ifndef CBOW_H_
#define CBOW_H_
#define MAX_STRING 100
#define EXP_TABLE_SIZE 1000
#define MAX_EXP 6
#define MAX_SENTENCE_LENGTH 1024
#define MAX_CODE_LENGTH 40
#define MAX_SENTENCE_NUM 6
#define ALIGNMENT_FACTOR 32
typedef float real;
extern real sentence_alpha[MAX_SENTENCE_NUM];
void TrainCPU(int sentence_num);
void initializeCPU();
void cleanUpCPU();
#endif
