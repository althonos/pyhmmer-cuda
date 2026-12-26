from libeasel.sq cimport ESL_SQ
from libhmmer.p7_tophits cimport P7_TOPHITS
from libhmmer.p7_pipeline cimport P7_PIPELINE
from libhmmer.p7_bg cimport P7_BG
from libhmmer.impl.p7_oprofile cimport P7_OPROFILE

cdef extern from * nogil:
    """
    extern "C" {
        extern int  p7_PipelineTail(P7_PIPELINE *pli, P7_OPROFILE *om, P7_BG *bg,
                                const ESL_SQ *sq, const ESL_SQ *ntsq,
                                P7_TOPHITS *hitlist, float fwdsc);
    }
    """
    int p7_PipelineTail(
        P7_PIPELINE *pli, 
        P7_OPROFILE *om, 
        P7_BG *bg,
        const ESL_SQ *sq,
        const ESL_SQ *ntsq,
        P7_TOPHITS *hitlist, 
        float fwdsc
    )