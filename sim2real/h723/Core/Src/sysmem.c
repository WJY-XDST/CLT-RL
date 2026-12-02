#include <errno.h>
#include <stddef.h>
#include <stdint.h>

extern char __heap_start__[], __heap_end__[];

void *_sbrk(ptrdiff_t increment)
{
    static uintptr_t next;
    const uintptr_t low = (uintptr_t)__heap_start__;
    const uintptr_t high = (uintptr_t)__heap_end__;
    if (next == 0) next = low;
    if (increment > (ptrdiff_t)(high - next) || increment < -(ptrdiff_t)(next - low)) {
        errno = ENOMEM;
        return (void *)-1;
    }
    const uintptr_t previous = next;
    next += increment;
    return (void *)previous;
}
