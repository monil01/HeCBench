//////////////////////////////////////////////////////////////////////////////
// Timer.h
// =======
// High Resolution Timer.
// This timer is able to measure the elapsed time with 1 micro-second accuracy
// in both Windows, Linux and Unix system 
//
//  AUTHOR: Song Ho Ahn (song.ahn@gmail.com)
// CREATED: 2003-01-13
// UPDATED: 2006-01-13
//
// Copyright (c) 2003 Song Ho Ahn
//////////////////////////////////////////////////////////////////////////////

// Serial adaptation: monotonic, measured CPU time.
#ifndef TIMER_H_DEF
#define TIMER_H_DEF
#include <chrono>
class Timer {
public:
    Timer();
    ~Timer();
    void start();
    void stop();
    void resume();
    double getElapsedTime();
    double getElapsedTimeInSec();
    double getElapsedTimeInMilliSec();
    double getElapsedTimeInMicroSec();
private:
    std::chrono::steady_clock::time_point start_, end_;
    bool stopped_;
};
#endif
