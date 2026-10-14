/*
Copyright 1998–2018 Bernhard Esslinger and the CrypTool Team. Permission
is granted to copy, distribute and/or modify this document under the terms of the
GNU Free Documentation License, Version 1.3 or any later version published by the
Free Software Foundation (FSF). A copy of the license is included in the section
entitled "GNU Free Documentation License".
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <cmath>
#include <new>
#include <cstdio>

#define B ((int)32)
#define T ((int)32)
#define THREADS ((int)B*T)
#define CLIMBINGS 150000
#define ALPHABET 26
#define totalBigrams ((int)ALPHABET*ALPHABET)
#define CAP ((float)999999.0)

#define ENCRYPTED_T "tteohtedanisroudesereguwocubsoitoabbofeiaiutsdheeisatsarsturesuaastniersrotnesctrctxdiwmhcusyenorndasmhaipnnptmaeecspegdeislwoheoiymreeotbsspiatoanihrelhwctftrhpuunhoianunreetrioettatlsnehtbaecpvgtltcirottonesnobeeeireaymrtohaawnwtesssvassirsrhabapnsynntitsittchitoosbtelmlaouitrehhwfeiaandeitciegfreoridhdcsheucrnoihdeoswobaceeaorgndlstigeearsotoetduedininttpedststntefoeaheoesuetvmmiorftuuhsurof"
#define ENCRYPTEDLEN ((int)sizeof(ENCRYPTED_T)-1)

#define DECRYPTED_T "thedistinctionbetweentherouteciphertranspositionandthesubstitutioncipherwherewholewordsaresubstitutedforlettersoftheoriginaltextmustbemadeonthebasisofthewordsactuallyuseditisbettertoconsidersuchamessageasaroutecipherwhenthewordsusedappeartohavesomeconsecutivemeaningbearingonthesituationathandasubstitutioncipherofthisvarietywouldonlybeusedfortransmissionofashortmessageofgreatimportanceandsecrecy"

#define KEY_LENGTH 30
#define SECTION_CONSTANT ENCRYPTEDLEN/KEY_LENGTH

#define HEUR_THRESHOLD_OP1 50
#define HEUR_THRESHOLD_OP2 70

#define OP1_HOP 4
#define OP2_HOP 2


#include "kernels.cpp"

bool extractBigrams(float *scores, const char* filename) {
  FILE *f=fopen(filename,"r");
  if(!f && !strcmp(filename,"../columnarSolver-cuda/data"))f=fopen("data","r");
  if(!f){fprintf(stderr,"Failed to open file %s. Exit\n",filename);return true;}
  bool seen[totalBigrams]={};int count=0;
  for(;;){
    char letters[3]={};float score=0;int got=fscanf(f,"%2s %f",letters,&score);
    if(got==EOF){if(ferror(f)){fclose(f);return true;}break;}
    if(got!=2||strlen(letters)!=2||letters[0]<'a'||letters[0]>'z'||letters[1]<'a'||letters[1]>'z'||
       !std::isfinite(score)||fabsf(score)>CAP/(2*ENCRYPTEDLEN)) {
      fprintf(stderr,"Invalid bigram table entry\n");fclose(f);return true;
    }
    int i=(letters[0]-'a')*ALPHABET+letters[1]-'a';scores[i]=score;
    if(!seen[i]){seen[i]=true;++count;}
  }
  bool failed=fclose(f)!=0||count!=totalBigrams;
  if(failed)fprintf(stderr,"Incomplete bigram table\n");
  return failed;
}

bool verify(int* encrMap) {
  bool pass = true;
  const char *expect = DECRYPTED_T;
  for (int j=0; j<ENCRYPTEDLEN; ++j) {
    if (encrMap[j] + 'a' != expect[j]) {
       pass = false; break;
    }
  }
  return pass;
}

float candidateScore(int* decrMsg, float* scores) {
  float total = 0.0;
  for (int j=0; j<ENCRYPTEDLEN-1; ++j) 
    total += scores[ALPHABET*decrMsg[j] + decrMsg[j+1]];  
  return total;
}


int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <path to file>\n", argv[0]);
    return 1;
  }
  const char* filename = argv[1];

  int encryptedMap[ENCRYPTEDLEN];

  for (int j=0; j<ENCRYPTEDLEN; ++j)
    encryptedMap[j] = ENCRYPTED_T[j] - 'a';

  float scores[totalBigrams];  
  bool fail = extractBigrams(scores, filename);
  if (fail) return 1;

  int* decrypted = new(std::nothrow) int[ENCRYPTEDLEN*THREADS];
  if(!decrypted){fprintf(stderr,"Allocation failed\n");return 1;}
  unsigned int state[THREADS];

  {
    auto start = std::chrono::steady_clock::now();

    for (int idx = 0; idx < THREADS; idx++) {
      state[idx] = idx;
      for (int i = 0; i < idx; i++)
        LCG_random_init(&state[idx]);
    }

    for(int team=0;team<B;++team) {
      float shared_scores[totalBigrams];
      // Complete source lane0 shared-table copy before any worker reads it.
      for(int j=0;j<totalBigrams;++j)shared_scores[j]=scores[j];
      for(int lane=0;lane<T;++lane) {
        if(!decodeKernel(scores,encryptedMap,state,decrypted,shared_scores,team*T+lane)) {
          delete[] decrypted;fprintf(stderr,"Invalid decoder domain\n");return 1;
        }
      }
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Kernel execution time %f (s)\n", time * 1e-9f);
  }

  int bestCandidate = 0;
  float bestScore = CAP;
  float* scoreHistory = new(std::nothrow) float[THREADS];
  if(!scoreHistory){delete[]decrypted;fprintf(stderr,"Allocation failed\n");return 1;}
  for(int i=0;i<ENCRYPTEDLEN*THREADS;++i)if(decrypted[i]<0||decrypted[i]>=ALPHABET){delete[]decrypted;delete[]scoreHistory;fprintf(stderr,"Invalid decoder output\n");return 1;}

  //  Calculating the best score ..
  for (int j=0; j<THREADS; ++j)  {
    float currentScore = candidateScore(&decrypted[ENCRYPTEDLEN*j], scores);
    scoreHistory[j] = currentScore;
    if (currentScore < bestScore) {
      bestScore = currentScore;
      bestCandidate = j;
    }
  }

  //printf("Best candidate score: %f\n", bestScore);
  bool pass = verify(&decrypted[ENCRYPTEDLEN*bestCandidate]);
  printf("%s\n", pass ? "PASS" : "FAIL");

  if(const char *prefix=getenv("COLUMNAR_SERIAL_DUMP")) {
    char path[4096];
    if(snprintf(path,sizeof(path),"%s.results.bin",prefix)>=int(sizeof(path))){delete[]decrypted;delete[]scoreHistory;return 1;}
    FILE *f=fopen(path,"wb");
    if(!f){perror("Columnar dump");delete[]decrypted;delete[]scoreHistory;return 1;}
    int header[4]={ENCRYPTEDLEN,THREADS,CLIMBINGS,bestCandidate};
    bool good=fwrite(header,sizeof(int),4,f)==4&&fwrite(scores,sizeof(float),totalBigrams,f)==totalBigrams&&
      fwrite(state,sizeof(unsigned),THREADS,f)==THREADS&&fwrite(decrypted,sizeof(int),ENCRYPTEDLEN*THREADS,f)==ENCRYPTEDLEN*THREADS&&
      fwrite(scoreHistory,sizeof(float),THREADS,f)==THREADS;
    if(fclose(f)!=0)good=false;
    if(!good){fprintf(stderr,"Columnar dump failed\n");delete[]decrypted;delete[]scoreHistory;return 1;}
  }
  delete[] decrypted;
  delete[] scoreHistory;
  return 0;
}
