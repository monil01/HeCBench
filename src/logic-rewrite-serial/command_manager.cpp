#include "serial_ops.h"
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <string>
#include "CLI11.hpp"
#include "command_manager.h"
#include "string_utils.h"

using strUtil::descWithDefault;



int readHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    if (vLiterals.size() < 2)
        return 1;
    aigman.readFile(vLiterals[1].c_str());
    return 0;
}

int writeHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    if (vLiterals.size() < 2)
        return 1;

    if (!strUtil::endsWith(vLiterals[1], ".aig")) {
        printf("write: only support .aig format!\n");
        return 1;
    }
    aigman.saveFile(vLiterals[1].c_str());
    return 0;
}

int timeHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    aigman.printTime();
    return 0;
}

int printStatsHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    aigman.printStats();
    return 0;
}

int balanceHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    int sortDecId = 1;
    for (int i = 1; i < vLiterals.size(); i++) {
        if (vLiterals[i] == "-s") {
            sortDecId = 0;
            printf("** balance without using id as tie break when sorting.\n");
        }
    }
    aigman.balance(sortDecId);
    return 0;
}

int rewriteHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    bool fUseZeros = false, fSerialDeduplicate = true;
    for (int i = 1; i < vLiterals.size(); i++) {
        if (vLiterals[i] == "-z") {
            fUseZeros = true;
        } else if (vLiterals[i] == "-d") {
            fSerialDeduplicate = true;
        }
    }
    aigman.rewrite(fUseZeros, fSerialDeduplicate);
    return 0;
}

int refactorHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    bool fUseZeros = false, fAlgMFFC = false;
    bool fCutSize = false;
    int cutSize = 12;
    for (int i = 1; i < vLiterals.size(); i++) {
        if (vLiterals[i] == "-z") {
            fUseZeros = true;
        } else if (vLiterals[i] == "-m") {
            fAlgMFFC = true;
        } else if (vLiterals[i] == "-K") {
            fCutSize = true;
            continue;
        }

        if (fCutSize) {
            try {
                cutSize = std::stoi(vLiterals[i]);
            } catch(std::invalid_argument const& ex) {
                printf("Wrong cut size format! Use default value 12. \n");
                cutSize = 12;
            }
            fCutSize = false;
        }
    }
    aigman.refactor(fAlgMFFC, fUseZeros, cutSize);
    return 0;
}

int strashHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    bool fCPU = false;
    for (int i = 1; i < vLiterals.size(); i++) {
        if (vLiterals[i] == "-c") {
            fCPU = true;
        }
    }
    aigman.strash(fCPU, true);
    return 0;
}

int resyn2Handler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    
    
    

    int cutSize = 12;

    CLI::App parser("Perform resyn2");
    parser.add_option("-K", cutSize, 
                      descWithDefault("maximum cut size used in refactoring", cutSize));
    
    std::string cmd = "";
    for (int i = 0; i < vLiterals.size(); i++) {
        cmd += vLiterals[i];
        if (i != vLiterals.size() - 1)
            cmd += " ";
    }

    try {
        parser.parse(cmd, true);
    } catch (const CLI::CallForHelp &e) {
        std::cout << parser.help();
        return 0;
    } catch (const CLI::ParseError &e) {
        return 1;
    }

    aigman.balance(1);
    aigman.rewrite(false, true);
    aigman.refactor(true, false, cutSize);
    aigman.strash(false, true);
    aigman.balance(1);
    aigman.rewrite(false, true);
    aigman.rewrite(true, true);
    aigman.rewrite(true, true);
    aigman.balance(0);
    aigman.refactor(true, true, cutSize);
    aigman.strash(false, true);
    aigman.rewrite(true, true);
    aigman.rewrite(true, true);
    aigman.balance(0);
    aigman.strash(false, true);

    return 0;
}



void CmdMan::registerAllCommands() {
    
    registerCommand("read", readHandler);
    registerCommand("write", writeHandler);
    registerCommand("time", timeHandler);
    registerCommand("ps", printStatsHandler);
    registerCommand("print_stats", printStatsHandler);

    
    registerCommand("b", balanceHandler);
    registerCommand("balance", balanceHandler);
    registerCommand("rw", rewriteHandler);
    registerCommand("rewrite", rewriteHandler);
    registerCommand("rf", refactorHandler);
    registerCommand("refactor", refactorHandler);
    registerCommand("st", strashHandler);
    registerCommand("strash", strashHandler);
    registerCommand("resyn2", resyn2Handler);

}

void CmdMan::registerCommand(const std::string & cmd, const CommandHandler & cmdHandlerFunc) {
    if (htCmdFuncs.find(cmd) != htCmdFuncs.end()) {
        printf("Command %s already added!\n", cmd.c_str());
        return;
    }

    htCmdFuncs[cmd] = cmdHandlerFunc;
}

void CmdMan::launchCommand(AIGMan & aigman, const std::string & cmd, const std::vector<std::string> & vLiterals) {
    if (vLiterals.size() == 0 || vLiterals[0] != cmd) {
        printf("Wrong argument format of command %s!\n", cmd.c_str());
        return;
    }

    auto cmdRet = htCmdFuncs.find(cmd);
    if (cmdRet == htCmdFuncs.end()) {
        printf("Command %s not registered, ignored.\n", cmd.c_str());
        return;
    }

    auto & cmdHandler = cmdRet->second;
    int ret = cmdHandler(aigman, vLiterals);
    if (ret == 1) {
        printf("Command %s not recognized or in wrong format!\n", cmd.c_str());
        return;
    }
}

