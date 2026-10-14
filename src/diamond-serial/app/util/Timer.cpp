//////////////////////////////////////////////////////////////////////////////
// Timer.cpp
// =========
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
#include "Timer.h"
Timer::Timer() : start_(std::chrono::steady_clock::now()), end_(start_), stopped_(false) {}
Timer::~Timer() {}
void Timer::start() { start_=std::chrono::steady_clock::now(); stopped_=false; }
void Timer::stop() { end_=std::chrono::steady_clock::now(); stopped_=true; }
void Timer::resume() {
    if(stopped_) { start_+=std::chrono::steady_clock::now()-end_; stopped_=false; }
}
double Timer::getElapsedTimeInMicroSec() {
    return std::chrono::duration<double,std::micro>((stopped_?end_:std::chrono::steady_clock::now())-start_).count();
}
double Timer::getElapsedTimeInMilliSec() { return getElapsedTimeInMicroSec()/1000.0; }
double Timer::getElapsedTimeInSec() { return getElapsedTimeInMicroSec()/1000000.0; }
double Timer::getElapsedTime() { return getElapsedTimeInSec(); }
