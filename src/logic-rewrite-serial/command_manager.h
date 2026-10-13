#include "serial_ops.h"
#pragma once

#include <unordered_map>
#include <string>
#include <functional>
#include "aig_manager.h"

using CommandHandler = std::function<int(AIGMan &, const std::vector<std::string> &)>;

class CmdMan {
public:
    CmdMan() {registerAllCommands();}

    void registerAllCommands();
    void registerCommand(const std::string & cmd, const CommandHandler & cmdHandlerFunc);
    void launchCommand(AIGMan & aigman, const std::string & cmd, const std::vector<std::string> & vLiterals);

private:
    std::unordered_map<std::string, CommandHandler> htCmdFuncs;
};
