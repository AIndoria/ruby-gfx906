#include "device.h"

namespace g9 {

size_t device_free_bytes() {
    size_t f = 0, t = 0;
    G9_CK(hipMemGetInfo(&f, &t));
    return f;
}

size_t device_total_bytes() {
    size_t f = 0, t = 0;
    G9_CK(hipMemGetInfo(&f, &t));
    return t;
}

} // namespace g9
