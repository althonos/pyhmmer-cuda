from cuda.bindings.cyruntime cimport cudaStream_t
from .oprofile cimport oprofile_t
from .cuFilter cimport cuFilterCtx_t


cdef extern from "impl_cuda/cuMSV.h" nogil:

    void cuMSVFilter(cuFilterCtx_t *ctx,
		oprofile_t* op,
		double passThres,
	    long long nseq,
	    long long int* seqOff_d,
		unsigned char* seqBuf_d,
		cudaStream_t stream)

cdef extern from "impl_cuda/cuBias.h" nogil:

    void cuBiasFilter(cuFilterCtx_t *ctx,
		oprofile_t* op,
		double passThres,
	    long long int* seqOff_d,
		unsigned char* seqBuf_d,
		cudaStream_t stream)

cdef extern from "impl_cuda/cuVit.h" nogil:

    void cuVitFilter(cuFilterCtx_t *ctx,
		oprofile_t* op,
		double passThres,
	    long long int* seqOff_d,
		unsigned char* seqBuf_d,
		cudaStream_t stream)

cdef extern from "impl_cuda/cuFwd.h" nogil:

    void cuFwdFilter(cuFilterCtx_t *ctx,
		oprofile_t* op,
		double passThres,
	    long long int* seqOff_d,
		unsigned char* seqBuf_d,
		cudaStream_t stream)

cdef extern from "impl_cuda/cuBck.h" nogil:

    void cuBckFilter(cuFilterCtx_t *ctx,
        oprofile_t* op,
        long long int* offs_d,
        unsigned char* seqs_d,
        cudaStream_t stream)

    