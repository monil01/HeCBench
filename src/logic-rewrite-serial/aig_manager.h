#include "serial_ops.h"
#pragma once

#include <string>
#include <vector>
#include <ctime>
#include "rewrite.h"

class AIGMan {
public:
    AIGMan(int mainManager = 1);
    ~AIGMan();

    
    int readFile(const char * path);
    void saveFile(const char * path);
    void printTime();
    void printStats();

    void testCommand(int mode);

    
    void strash(bool fCPU = false, bool fRecordTime = true);
    void balance(int sortDecId = 1);
    void rewrite(bool fUseZeros = false, bool fSerialDeduplicate = false);
    void refactor(bool fAlgMFFC = false, bool fUseZeros = false, int cutSize = 12);

    
    void allocHost();
    void allocDevice();
    void toHost();
    void toDevice();
    void clearHost();
    void clearDevice();

    
    void resetTime();
    void setAigCreated(int aigCreated);
    void setPrevCmdRewrite(int prevCmdRewrite);
    AIGMan * getAuxAig(const std::string & name);
    void addAuxAig(AIGMan * pManAux);

    
    void show();
    void showDevice();

    
    int nObjs;   
    int nPIs;
    int nPOs;
    int nNodes;
    int nLevels; 
    int * pFanin0, * pFanin1; 
    int * pOuts;              
    int * pNumFanouts;
    int * pLevel;  

    std::string moduleName; 
    std::string modulePath; 
    std::string moduleInfo; 
    int deviceAllocated; 

    
    int * d_pnObjs;
    int * d_pnPIs;
    int * d_pnPOs;
    int * d_pnNodes;
    int * d_pFanin0, * d_pFanin1;
    int * d_pOuts;
    int * d_pNumFanouts;
    int * d_pLevel;  

    
    
    std::vector<AIGMan *> vManAux;

private:
    int readFromMemory(char * pContents, int nFileSize);

    void resetRewriteManager();
    void updateFromRewriteManager(int deduplicateMode = 0);

    int mainManager; 
    int aigCreated = 0; 

    
    clock_t prevAlgTime = 0;
    clock_t totalAlgTime = 0;
    clock_t prevFullTime = 0;
    clock_t totalFullTime = 0;

    
    int prevCmdRewrite = 0;
    rw::CPUSolver rwMan;

};
