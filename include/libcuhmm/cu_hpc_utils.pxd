from libeasel.sq cimport ESL_SQ
from cuda.bindings.cyruntime cimport cudaStream_t
from .oprofile cimport oprofile_t
from .cu_hpc_globals cimport hmmBuffer_t

cdef extern from "cu_hpc_utils.h" nogil:

    ctypedef enum sortDir_t:
        SORT_ASC
        SORT_DESC

    ctypedef struct cudaHmmData_t:
        int tothmm
        oprofile_t* cuOP_h
        size_t* offs
        size_t alloc_size
        unsigned char* memptr_h

    ctypedef struct cudaSeqData_t:
        long long int* seqOff_m
        unsigned char* seqBuf_m
        size_t seqBuf_size
        size_t seqBuf_alloc
        int ndev
        int* devs
        cudaStream_t* stream

    cudaSeqData_t* getCudaSeqbuf(int ndev, int* devs, int seq_buffer_len, int seq_len_avg_estimate)
    void destroyCudaSeqbuf(cudaSeqData_t *cuseqs)
    void sortSeq(sortDir_t dir, int n, ESL_SQ** seqs)
    void seq_buffer_concat(int nseq, long long int totlen, ESL_SQ** seqs, cudaSeqData_t* cuseqs)

    cudaHmmData_t* getCudaHmmbuf(int hmm_buffer_len)
    void destroyCudaHmmbuf(cudaHmmData_t* cuhmms)
    void sortHmm(sortDir_t dir, int n, hmmBuffer_t** hmms)
    void hmm_buffer_convert(int nhmm, hmmBuffer_t** hmms, cudaHmmData_t *cuhmms)