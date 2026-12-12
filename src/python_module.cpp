#include <Python.h>

// The Python API calls the exported qs_* functions through ctypes.
static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_quditstim_native", nullptr, -1, nullptr
};

PyMODINIT_FUNC PyInit__quditstim_native(void) {
    return PyModule_Create(&module);
}
