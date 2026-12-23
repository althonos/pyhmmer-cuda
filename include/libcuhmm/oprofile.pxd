
from libhmmer.impl.p7_oprofile cimport P7_OPROFILE
from cuda.bindings.cyruntime cimport cudaStream_t

cdef extern from "impl_cuda/oprofile.h" nogil:

    ctypedef struct oprofile_t:
        int M
        int K
        int Kp

        size_t totalMem_alloc
        size_t totalMem_sz
        unsigned char *totalMem_d

    void optProfileDestroy(oprofile_t *op)

    void optProfileInit(int device)
    void optProfileDev_SetEmpty(int device, size_t init_size, oprofile_t *op)
    void optProfileHostToDev(int device, oprofile_t *op_h, oprofile_t *op_d, cudaStream_t stream)
    void optProfileDestroyHost(oprofile_t *op)
    void optProfileDestroyDev(oprofile_t *op)

    void optProfile_from_p7Opt_getSize(P7_OPROFILE *p7_op, oprofile_t *op)
    void optProfile_from_p7Opt_convert_extmem(P7_OPROFILE *p7_op, oprofile_t *op, unsigned char *mem)
    void optProfileGetHost_from_p7Opt(P7_OPROFILE *p7_op, oprofile_t *op)
