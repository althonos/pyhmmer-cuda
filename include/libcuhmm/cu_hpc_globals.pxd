from openmp cimport omp_lock_t
from libhmmer.p7_pipeline cimport P7_PIPELINE
from libhmmer.p7_bg cimport P7_BG
from libhmmer.p7_tophits cimport P7_TOPHITS
from libhmmer.impl.p7_oprofile cimport P7_OPROFILE

cdef extern from "hpc_globals.h" nogil:
    
    ctypedef struct hmmBuffer_t:
        P7_BG* bg
        P7_PIPELINE* pli
        P7_TOPHITS* th
        P7_OPROFILE* om
        omp_lock_t merge_lock        
