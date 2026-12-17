include(CythonExtension)

cython_extension(cuda   LINKS libcuhmm DIRECTIVES -E HMMER_IMPL=${HMMER_IMPL})
