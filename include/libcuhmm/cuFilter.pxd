cdef extern from "impl_cuda/cuFilter.h" nogil:

    ctypedef struct cuFilterCtx_t:
        int device
        long long int maxSeqNum

        unsigned int* ssvSeqMaxE_d
        long long int* ssvFailNum_h
        long long int* ssvFailNum_d
        long long int* ssvFailInd_d

        long long int* msvPassNum_h
        long long int* msvPassNum_d
        long long int* msvPassInd_d
        float* msvScore_d

        long long int* biasPassNum_h
        long long int* biasPassNum_d
        long long int* biasPassInd_d
        float* biasScore_d

        long long int* vitPassNum_h
        long long int* vitPassNum_d
        long long int* vitPassInd_d
        float* vitScore_d

        long long int* fwdPassNum_h
        long long int* fwdPassNum_d
        long long int* fwdPassInd_d
        float* fwdPassScr_d
        float* fwdScore_d

        long long int* fwdPassSrc_d
        long long int* fwdXmxOff_d
        long long  xmxBufLen
        float* fwdXmxBuf_d

        long long int* bckPassNum_h
        long long int* bckPassNum_d
        long long int* bckPassInd_d
        float* bckScore_d

        long long int* bckXmxOff_d
        float* bckXmxBuf_d
        unsigned char* bckHasOwnScale_d

        double* P_d