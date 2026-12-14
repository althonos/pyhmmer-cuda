include(CythonExtension)

cython_extension(_lib   LINKS libcuhmm DIRECTIVES -E HMMER_IMPL=${HMMER_IMPL})
