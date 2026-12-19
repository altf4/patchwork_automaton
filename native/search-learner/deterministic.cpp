#include <ATen/Context.h>
extern "C" void reproducible() {
    at::globalContext().setDeterministicAlgorithms(true, false);
}
