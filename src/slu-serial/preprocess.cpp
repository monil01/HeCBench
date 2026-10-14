#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "math.h"
#include "nicslu.h"
#include "nicslu_util.h"
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <limits>
#include <cmath>

// Protect the original sorted-column reader from malformed counts/indices and
// unsupported MatrixMarket variants; valid original bytes/order are not changed.
static bool valid_matrix(char* name) {
    if(!name)return false;
    std::ifstream f(name);std::string line;
    if(!f)return false;
    while(std::getline(f,line)) {
        if(line.empty())continue;
        if(line[0]=='%') {
            if(line.rfind("%%MatrixMarket",0)==0&&line!="%%MatrixMarket matrix coordinate real general"&&
               line!="%%MatrixMarket matrix coordinate real general\r")return false;
            continue;
        }
        break;
    }
    unsigned long long n,m,nz;
    std::istringstream header(line);std::string extra;
    if(!(header>>n>>m>>nz)||header>>extra||n==0||m!=n||n>2147483647ULL||nz==0||nz>4294967295ULL)return false;
    unsigned long long prev=0;
    std::unordered_set<unsigned> seen;
    for(unsigned long long p=0;p<nz;++p) {
        unsigned long long row,col;double value;
        if(!(f>>row>>col>>value)||!std::isfinite(value)||row<1||row>n||col<1||col>n||col<prev)return false;
        if(col!=prev)seen.clear();
        if(!seen.insert(unsigned(row)).second)return false;
        prev=col;
    }
    return !(f>>extra);
}

int my_DumpA(SNicsLU *nicslu, double **ax, unsigned int **ai, unsigned int **ap)
{
    uint__t n, nnz;
    double *ax0;
    unsigned int *ai0, *ap0;
    uint__t *rowperm, *pinv, *piv, oldrow, start, end;
    uint__t i, j, p;

    if (NULL == nicslu || NULL == ax || NULL == ai || NULL == ap)
    {
        return -1;
    }

    if (*ax != NULL)
    {
        free(*ax);
        *ax = NULL;
    }
    if (*ai != NULL)
    {
        free(*ai);
        *ai = NULL;
    }
    if (*ap != NULL)
    {
        free(*ap);
        *ap = NULL;
    }

    n = nicslu->n;
    nnz = nicslu->nnz;
    ax0 = nicslu->ax;
    ai0 = nicslu->ai;
    ap0 = nicslu->ap;
    rowperm = nicslu->row_perm;/*row_perm[i]=j-->row i in the permuted matrix is row j in the original matrix*/
    pinv = (uint__t *)nicslu->pivot_inv;/*pivot_inv[i]=j-->column i is the jth pivot column*/
    piv = (uint__t *)nicslu->pivot;

    //generate pivot and pivot_inv for function NicsLU_DumpA
    for (i = 0; i < n; ++i)
    {
        pinv[i] = i;
        piv[i] = i;
    }

    *ax = (double *)malloc(sizeof(double)*nnz);
    *ai = (unsigned int *)malloc(sizeof(unsigned int)*nnz);
    *ap = (unsigned int *)malloc(sizeof(unsigned int)*(n+1));
    // *ax = (real__t *)malloc(sizeof(real__t)*nnz);
    // *ai = (uint__t *)malloc(sizeof(uint__t)*nnz);
    // *ap = (uint__t *)malloc(sizeof(uint__t)*(n+1));

    if (NULL == *ax || NULL == *ai || NULL == *ap)
    {
        goto FAIL;
    }
    (*ap)[0] = 0;

    p = 0;
    for (i=0; i<n; ++i)
    {
        oldrow = rowperm[i];
        start = ap0[oldrow];
        end = ap0[oldrow+1];
        (*ap)[i+1] = (*ap)[i] + end - start;

        for (j=start; j<end; ++j)
        {
            (*ax)[p] = ax0[j];
            (*ai)[p++] = pinv[ai0[j]];
        }
    }

    return 0;

FAIL:
    if (*ax != NULL)
    {
        free(*ax);
        *ax = NULL;
    }
    if (*ai != NULL)
    {
        free(*ai);
        *ai = NULL;
    }
    if (*ap != NULL)
    {
        free(*ap);
        *ap = NULL;
    }
    return -2;
}

int preprocess(char *matrixName, SNicsLU *nicslu, double **ax, unsigned int **ai, unsigned int **ap)
{
    int ret;
    uint__t n=0, nnz=0;

    // nicslu = (SNicsLU *)malloc(sizeof(SNicsLU));
    if(!valid_matrix(matrixName)){printf("Read invalid matrix\n");return -1;}
    if(NicsLU_Initialize(nicslu)!=NICS_OK)return -1;

    printf("Reading matrix...\n");

    ret = NicsLU_ReadTripletColumnToSparse(matrixName, &n, &nnz, ax, ai, ap);
    if (ret == NICSLU_MATRIX_INVALID)
    {    
        printf("Read invalid matrix\n");
        goto EXIT;
    }
    else if (ret == NICSLU_FILE_CANNOT_OPEN) 
    {    
        printf("File cannot open\n");
        goto EXIT;
    }
    else if (ret != NICS_OK) 
    {    
        printf("Open file error\n");
        goto EXIT;
    }

    ret=NicsLU_CreateMatrix(nicslu, n, nnz, *ax, *ai, *ap);
    if(ret!=NICS_OK)goto EXIT;
    nicslu->cfgi[0] = 1;
    nicslu->cfgf[1] = 0;

    printf("Preprocessing matrix...\n");

    ret=NicsLU_Analyze(nicslu);
    if(ret!=NICS_OK){printf("Preprocessing failed: %d\n",ret);goto EXIT;}
    printf("Preprocessing time: %f ms\n", nicslu->stat[0] * 1000);

    return my_DumpA(nicslu, ax, ai, ap);
EXIT:
    // Caller owns cleanup, including every failure path.
    return -1;

}
