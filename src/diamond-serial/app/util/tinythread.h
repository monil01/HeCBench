// Serial compatibility interface: tasks execute immediately on the caller.
// No operating-system threads or synchronization primitives are used.
#ifndef DIAMOND_SERIAL_RUNTIME_H
#define DIAMOND_SERIAL_RUNTIME_H
#include <stdexcept>
namespace tthread {
struct mutex {
    void lock() {}
    void unlock() {}
    bool try_lock() { return true; }
};
typedef mutex fast_mutex;
struct condition_variable {
    void notify_all() {}
    void notify_one() {}
    void wait(mutex&) { throw std::logic_error("Unexpected wait in serial scheduler"); }
};
struct thread {
    thread(void (*task)(void*), void* arg) { task(arg); }
    void join() {}
    static unsigned hardware_concurrency() { return 1; }
    static unsigned get_current_thread_id() { return 0; }
};
}
#endif
