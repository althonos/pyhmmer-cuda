from openmp cimport omp_lock_t

from .oprofile cimport oprofile_t
from .cuFilter cimport cuFilterCtx_t
from cuda.bindings.cyruntime cimport cudaStream_t

cdef extern from "impl_cuda/cu_slot.h" nogil:

    ctypedef struct slotInfo_t:
        int dev
        int numa_node
        cudaStream_t stream
        cuFilterCtx_t *ctx
        oprofile_t *cuOP_d
        long long int *xmxOff_h
        float     *fwdXmxBuf_h
        float     *bckXmxBuf_h
        size_t    xmxBuf_alloc
        unsigned char* bckHasOwnScale_h
        long long int *fwdPassInd_h
        float     *fwdPassScr_h

    ctypedef struct slotFifo_t:
        int size
        int count
        int first
        int* vals
        omp_lock_t lock
        slotInfo_t* info

    ctypedef struct slotPool_t:
        int numa_nodes
        int total_slots
        const unsigned char **node_mem_ptr
        slotFifo_t* fifo

    slotPool_t* slotPoolCreate(
        int ndev, 
        int* devs, 
        int nstream,
        int seq_buffer_len,
        int init_seq_len_alloc_size,
        int init_dev_oprofile_size,
    )

    slotInfo_t* slotGet(int node, slotPool_t* pool)
    void slotPut(slotInfo_t* info, slotPool_t* pool)
    void slotPoolDestroy(slotPool_t* pool)
    