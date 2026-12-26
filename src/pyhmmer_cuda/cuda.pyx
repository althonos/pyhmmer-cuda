# coding: utf-8
# cython: language_level=3

# Patch to ensure that HMMER and easel are included with the C ABI --
# otherwise the name mangling fucks up the linking to the PyHMMER
# binaries
# (and we have to use C++ ABI otherwise we can't use the cuda.bindings
# Cython headers which are extern C++...)
cdef extern from *:
    """
    #ifdef __cplusplus
    extern "C" {
    #endif
    #include "easel.h"
    #include "hmmer.h"
    #ifdef __cplusplus
    }
    #endif
    """

# --- C imports --------------------------------------------------------------

cimport openmp
from libc.stdlib cimport malloc, free
from libc.stdio cimport printf
from libc.string cimport memcpy, memset
from libcpp.string cimport string

cimport libeasel
cimport libhmmer.p7_bg
cimport libhmmer.p7_pipeline
cimport libhmmer.p7_profile
cimport libhmmer.p7_tophits
cimport libhmmer.impl.p7_omx
cimport libhmmer.impl.p7_oprofile
cimport libhmmer.modelconfig
from libeasel.sq cimport ESL_SQ
from libeasel.getopts cimport ESL_GETOPTS
from libhmmer.logsum cimport p7_FLogsumInit
from libhmmer.p7_bg cimport P7_BG
from libhmmer.p7_pipeline cimport P7_PIPELINE, p7_pipemodes_e, p7_zsetby_e, p7_strands_e, p7_complementarity_e
from libhmmer.p7_hit cimport p7_hitflags_e, P7_HIT
from libhmmer.p7_tophits cimport P7_TOPHITS
from libhmmer.impl.p7_oprofile cimport P7_OPROFILE
from libhmmer.p7_profile cimport P7_PROFILE

from pyhmmer.easel cimport (
    Alphabet,
    DigitalSequence,
    DigitalSequenceBlock,
    SequenceFile,
    VectorF,
    VectorU8,
)
from pyhmmer.plan7 cimport (
    Background,
    Pipeline,
    TopHits,
    HMM,
    HMMFile,
    Profile,
    OptimizedProfile,
)

# --- CUDA imports -----------------------------------------------------------

cimport cuda.bindings.cyruntime
cimport cuda.bindings.cydriver
from cuda.bindings.cydriver cimport CUresult
from cuda.bindings.cyruntime cimport cudaError_t, cudaStream_t, cudaMemcpyKind

cimport libcuhmm.oprofile
cimport libcuhmm.cu_slot
cimport libcuhmm.cu_hpc_utils
cimport libcuhmm.p7_pipeline
from libcuhmm.oprofile cimport oprofile_t
from libcuhmm.cu_slot cimport slotPool_t, slotInfo_t
from libcuhmm.cu_hpc_utils cimport cudaHmmData_t, cudaSeqData_t
from libcuhmm.cu_hpc_globals cimport hmmBuffer_t
from libcuhmm.cuFilter cimport cuFilterCtx_t
from libcuhmm.impl_cuda cimport (
    cuMSVFilter,
    cuBiasFilter,
    cuVitFilter,
    cuFwdFilter,
    cuBckFilter,
)


cdef int _check_cuda(cudaError_t err) except 1 nogil:
    cdef const char* s
    if err != cuda.bindings.cyruntime.cudaSuccess:
        s = cuda.bindings.cyruntime.cudaGetErrorString(err)
        raise RuntimeError("CUDA error encountered: {}", s.encode('ascii', 'ignore'))
    return 0


cdef int _hmm_buffer_convert_single(hmmBuffer_t *hmm, cudaHmmData_t* cuhmms) except 1 nogil:
    cdef (hmmBuffer_t*)[1] hmms
    hmms[0] = hmm
    libcuhmm.cu_hpc_utils.hmm_buffer_convert(1, hmms, cuhmms)
    return 0


cdef int _seq_buffer_convert(ESL_SQ **seqs, int nseq, size_t totlen, cudaSeqData_t *cuseqs) except 1 nogil:
    libcuhmm.cu_hpc_utils.seq_buffer_concat(nseq, totlen, seqs, cuseqs)
    return 0


cdef extern from *:
    """
    int g_work_counter;
    int g_do_proc_work;
    int g_do_proc_cpu_work;
    int g_do_proc_cpu_work_final;
    """
    int g_work_counter
    int g_do_proc_work
    int g_do_proc_cpu_work
    int g_do_proc_cpu_work_final


# --- Python imports ---------------------------------------------------------

import threading

from pyhmmer.errors import (
    AllocationError,
    UnexpectedError,
    AlphabetMismatch,
    MissingCutoffs,
    InvalidParameter,
    InvalidHMM,
)

# --

ctypedef fused SearchTargets:
    SequenceFile
    CUDADigitalSequenceBlock

ctypedef fused SearchQuery:
    HMM
    Profile
    OptimizedProfile

# ---

cdef extern from *:
    """
    #define PYHMMER_COMPILE_TIME_MAX_GPUS 16
    """
    const size_t PYHMMER_COMPILE_TIME_MAX_GPUS

cdef size_t HMMER_TARGET_LIMIT = 100000
cdef size_t INITIAL_SEQLEN_ALLOC_SIZE = 360
cdef size_t INITIAL_DEV_OPROFILE_SIZE = 1024 * 1024

# ---

ctypedef struct partialResult_t:
    int nseq
    ESL_SQ **seqs_compact
    float *fwdPassScr
    unsigned char *bckHasOwnScale
    long long *xmxOff
    float *fwdXmxBuf
    float *bckXmxBuf


cdef class _PartialSearchResult:
    """An opaque object representing a partial result from the GPU pipeline.

    Call `_PartialSearchResult.finish` to run the domain definition and 
    obtain the finalized `~pyhmmer.plan7.TopHits` for the ongoing query.

    """
    #
    cdef hmmBuffer_t      hmmbuf
    cdef Background       background # owner of hmmbuf.bg
    cdef Pipeline         pli        # owner of hmmbuf.pli
    cdef TopHits          hits       # owner of hmmbuf.th
    cdef OptimizedProfile om         # owner of hmmbuf.om

    #
    cdef partialResult_t      res
    cdef DigitalSequenceBlock seqs           # owner of res.seqs_compact
    cdef VectorF              fwdPassScr     # owner of res.fwdPassScr
    cdef VectorU8             bckHasOwnScale # owner of res.bckHasOwnScale
    # cdef VectorI64
    cdef VectorF              fwdXmxBuf      # owner of fwdXmxBuf
    cdef VectorF              bckXmxBuf      # owner of bckXmxBuf

    def __cinit__(self):
        # zero-initialize query buffer
        self.hmmbuf.bg = NULL
        self.hmmbuf.pli = NULL
        self.hmmbuf.th = NULL
        self.hmmbuf.om = NULL
        openmp.omp_init_lock(&self.hmmbuf.merge_lock)
        # zero-initialize result buffer
        self.res.nseq = 0
        self.res.seqs_compact = NULL
        self.res.fwdPassScr = NULL
        self.res.bckHasOwnScale = NULL
        self.res.xmxOff = NULL
        self.res.bckXmxBuf = NULL

    # def __init__(
    #     self,
    #     Background background not None,
    #     Pipeline pipeline not None,
    # )

    @staticmethod
    cdef int _finish_seq_cpu(
        int nseq,
        ESL_SQ **seqs_compact,
        float *fwdPassScr,
        unsigned char *bckHasOwnScale,
        long long *xmxOff,
        float *fwdXmxBuf,
        float *bckXmxBuf,
        hmmBuffer_t *hmm,
    ) except 1 nogil:
        
        cdef int           i
        cdef string        err
        cdef long long int xoff
        cdef long long int xlen
        cdef float         fwdsc
        cdef P7_OPROFILE*  om    = NULL
        cdef P7_BG*        bg    = NULL
        cdef P7_PIPELINE*  pli   = NULL
        cdef P7_TOPHITS*   th    = NULL

        if nseq > 0:

            # private profile, background model, pipeline and hit list for this task
            # NB(@althonos): no need for a private copy, as this object already
            #                owns the optimized profile (copy created at the
            #                end of CUDAPipeline._search_loop_gpu)
            om  = hmm.om
            bg  = hmm.bg #libhmmer.p7_bg.p7_bg_Create(hmm.bg.abc)
            pli = libhmmer.p7_pipeline.p7_pipeline_Create(NULL, om.M, 100, False, p7_pipemodes_e.p7_SEARCH_SEQS)
            th  = libhmmer.p7_tophits.p7_tophits_Create()

            # Every work unit must judge candidate hits against the same search
            # space. At the default Z_setby == p7_ZSETBY_NTARGETS, p7_pli_NewSeq()
            # keeps resetting pli->Z to this unit's *running* sequence count, so
            # p7_pli_TargetReportable() depends on how the dynamic load balancer
            # happened to split the buffer. That varies run to run, so the set of
            # hits created (including ones later rejected) varies too -- and
            # p7_tophits_Targets() sizes its columns from the whole list, so the
            # output reflows. Merging is unaffected: the master pipeline keeps
            # Z_setby == p7_ZSETBY_NTARGETS and still accumulates the true total.
            # FIXME
            # if (outinfo->nseq_db > 0) {
            #        pli->Z       = (double) outinfo->nseq_db;
            #        pli->Z_setby = p7_ZSETBY_OPTION;   /* stops p7_pli_NewSeq overwriting Z */
            # }

            if not pli.do_biasfilter:
                raise NotImplementedError("Pipeline path without Bias filter not yet implmenented in GPU!")
            if pli.mode == p7_pipemodes_e.p7_SCAN_MODELS:  # FIXME: unreachable?
                raise NotImplementedError("SCAN MODEL pipeline path not yet implmenented in GPU!")

            libhmmer.p7_pipeline.p7_pli_NewModel(pli, om, bg)
            for i in range(nseq):
                fwdsc = fwdPassScr[i]

                # this accumulates pli->nseqs and pli->nres
                # only for the passed sequences and they are
                # overwritten after the loop with the correct value
                # but I'll keep it here because if also sets:
                #
                # if (pli->Z_setby == p7_ZSETBY_NTARGETS && pli->mode == p7_SEARCH_SEQS) pli->Z = pli->nseqs;
                #
                libhmmer.p7_pipeline.p7_pli_NewSeq(pli, seqs_compact[i])
                libhmmer.p7_bg.p7_bg_SetLength(bg, seqs_compact[i].n)
                libhmmer.impl.p7_oprofile.p7_oprofile_ReconfigLength(om, seqs_compact[i].n)

                # copy into p7 structures:
                #   * fwd xmx buffer
                #   * bck xmx buffer
                #   * hasOwnScale

                xoff = xmxOff[i]
                xlen = xmxOff[i+1] - xoff

                libhmmer.impl.p7_omx.p7_omx_GrowTo(pli.oxf, om.M, 0, seqs_compact[i].n)
                libhmmer.impl.p7_omx.p7_omx_GrowTo(pli.oxb, om.M, 0, seqs_compact[i].n)

                if xlen != (seqs_compact[i].n+1)*6:
                    # err = "%s:%d: error, returned xmx cuda buffer has wrong size for sequence %d/%d  with length %ld, should be %ld instead of %lld\n"
                    # libhmmer.p7_Fail(err.data(), __FILE__, __LINE__, i, nseq, seqs_compact[i].n, (seqs_compact[i].n+1)*6, xlen)
                    raise RuntimeError("xmx cuda buffer has wrong size")

                memcpy(pli.oxf.xmx, fwdXmxBuf+xoff, sizeof(float)*xlen);
                memcpy(pli.oxb.xmx, bckXmxBuf+xoff, sizeof(float)*xlen);

                pli.oxf.M = om.M
                pli.oxf.L = seqs_compact[i].n
                pli.oxf.has_own_scales = True # shouldn't be necessary

                pli.oxb.M = om.M
                pli.oxb.L = seqs_compact[i].n
                pli.oxb.has_own_scales = bool(bckHasOwnScale[i])

                status = libcuhmm.p7_pipeline.p7_PipelineTail(pli, om, bg, seqs_compact[i], NULL, th, fwdsc) 
                if status != libeasel.eslOK:
                    raise UnexpectedError(status, "p7_PipelineTail")
                libhmmer.p7_pipeline.p7_pipeline_Reuse(pli)

            openmp.omp_set_lock(&hmm.merge_lock)
            libhmmer.p7_tophits.p7_tophits_Merge(hmm.th, th)
            openmp.omp_unset_lock(&hmm.merge_lock)

            # libhmmer.impl.p7_oprofile.p7_oprofile_Destroy(om)
            # libhmmer.p7_bg.p7_bg_Destroy(bg)
            libhmmer.p7_pipeline.p7_pipeline_Destroy(pli)
            libhmmer.p7_tophits.p7_tophits_Destroy(th)

            free(seqs_compact)
            free(fwdPassScr)
            free(bckHasOwnScale)
            free(xmxOff)
            free(fwdXmxBuf)
            free(bckXmxBuf)

        return 0

    @property
    def query(self):
        """`HMM`, `Profile` or `OptimizedProfile`: the search query.
        """
        return self.hits.query

    cpdef TopHits finish(self):
        """Run the domain definition and finish computing the hits.
        """
        # guard to avoid being called more than once
        if self.hits is None:
            raise RuntimeError("finish() called more than once")
        # finish processing on the CPU
        with nogil:
            _PartialSearchResult._finish_seq_cpu(
                self.res.nseq,
                self.res.seqs_compact,
                self.res.fwdPassScr,
                self.res.bckHasOwnScale,
                self.res.xmxOff,
                self.res.fwdXmxBuf,
                self.res.bckXmxBuf,
                &self.hmmbuf,
            )
            # sort hits and set bookkeeping attributes
            self.hits._sort_by_key()
            self.hits._threshold(self.pli)
        # record the query metadata
        self.hits._empty = False
        hits, self.hits = self.hits, None
        return hits


cdef class CUDAPipeline(Pipeline):
    """A CUDA-accelerated HMMER3 pipeline.

    The Plan7 pipeline is composed of a multiple filters to eliminate false 
    positives before running the full forward-backward algorithm and 
    the domain definition for hit sequences. ``cu_hpc_hmmer`` provides CUDA
    kernels to run the pre-filters and the forward-backward algorithms on
    the GPU, leaving only the domain definition to be done on the CPU.

    This class provides a `~pyhmmer.plan7.Pipeline` implementation in which 
    `~CUDAPipeline.search_hmm` runs the search loop on the GPU. To do so, the
    pipeline needs to be instantiated with a `~pyhmmer_cuda.cuda.CUDASlot`,
    which controls the pipeline's access to a GPU as controled in a 
    `~pyhmmer_cuda.cuda.CUDASlotPool`.

    Attributes:
        alphabet (`~pyhmmer.easel.Alphabet`): The alphabet for which the
            pipeline is configured.
        background (`~pyhmmer.plan7.Background`): The null background model
            to use to compute scores.
        randomness (`~pyhmmer.easel.Randomness`): The random number generator
            being used by the pipeline.
        slot (`~pyhmmer_cuda.cuda.CUDASlot`): The CUDA slot used by the 
            pipeline to submit computations to the GPU.

    """
    cdef cudaHmmData_t* _cuhmms
    cdef readonly CUDASlot slot

    def __cinit__(self):
        self._cuhmms = NULL

    def __init__(
        self,
        Alphabet alphabet,
        Background background = None,
        *,
        CUDASlot slot not None,
        **kwargs,
    ):
        super().__init__(alphabet, background, **kwargs)

        self.slot = slot
        self._cuhmms = libcuhmm.cu_hpc_utils.getCudaHmmbuf(1)
        if self._cuhmms == NULL:
            raise AllocationError("cudaHmmData_t", sizeof(cudaHmmData_t))

    def __dealloc__(self):
        libcuhmm.cu_hpc_utils.destroyCudaHmmbuf(self._cuhmms)

    # --- Utils --------------------------------------------------------------

    cdef P7_OPROFILE* _get_om_from_query(self, SearchQuery query) except NULL:
        assert self._pli != NULL

        if SearchQuery is OptimizedProfile:
            return (<OptimizedProfile> query)._om

        if SearchQuery is HMM:
            # reallocate the profile if it is too small, otherwise just clear it
            libhmmer.p7_profile.p7_profile_Destroy(self.profile._gm)
            self.profile._gm = libhmmer.p7_profile.p7_profile_Create(query.M, self.alphabet._abc)
            if self.profile._gm == NULL:
                raise AllocationError("P7_PROFILE", sizeof(P7_OPROFILE))
            # configure the profile from the query HMM
            self.profile.configure(<HMM> query, self.background, 10)
            # use the local profile as a query
            return self._get_om_from_query[Profile](self.profile)

        if SearchQuery is Profile:
            # reallocate the optimized profile if it is too small
            libhmmer.impl.p7_oprofile.p7_oprofile_Destroy(self.opt._om)
            self.opt._om = libhmmer.impl.p7_oprofile.p7_oprofile_Create(query.M, self.alphabet._abc)
            if self.opt._om == NULL:
                raise AllocationError("P7_OPROFILE", sizeof(P7_OPROFILE))
            # convert the profile to an optimized one
            self.opt.convert(self.profile)
            # use the temporary optimized profile
            return self.opt._om

        else:
            ty = type(query).__name__
            raise TypeError(f"Expected HMM, Profile or OptimizedProfile, found {ty}")

    # --- Methods ------------------------------------------------------------

    cpdef _PartialSearchResult _search_hmm_gpu(
        self,
        SearchQuery query,
        SearchTargets sequences,
    ):
        assert self._pli != NULL
        assert query is not None
        assert sequences is not None

        cdef size_t               L
        cdef str                  ty
        cdef int                  status
        cdef int                  allocM
        cdef P7_OPROFILE*         om     = NULL
        cdef _PartialSearchResult res    = None

        # --- Check objects --------------------------------------------------

        # check that the sequence file is in digital mode
        if SearchTargets is SequenceFile:
            raise NotImplementedError("file targets are not supported by CUDA pipeline")

        # check that all alphabets are consistent
        if not self.alphabet._eq(query.alphabet):
            raise AlphabetMismatch(self.alphabet, query.alphabet)
        if not self.alphabet._eq(sequences.alphabet):
            raise AlphabetMismatch(self.alphabet, sequences.alphabet)
        # get sequences fit the HMMER target limit
        if SearchTargets is CUDADigitalSequenceBlock:
            if sequences and len(sequences.largest()) > HMMER_TARGET_LIMIT:
               raise ValueError(f"sequence length over comparison pipeline limit ({HMMER_TARGET_LIMIT})")

        # --- HMM buffer preparation -----------------------------------------

        # get the optimized profile from the query
        if SearchQuery is HMM:
            om = self._get_om_from_query[HMM](query)
        elif SearchQuery is Profile:
            om = self._get_om_from_query[Profile](query)
        elif SearchQuery is OptimizedProfile:
            om = self._get_om_from_query[OptimizedProfile](query)

        # --- Results buffer preparation -------------------------------------

        res = _PartialSearchResult.__new__(_PartialSearchResult)
        res.hits = TopHits(query)
        res.hmmbuf.th = res.hits._th
        res.background = self.background
        res.hmmbuf.bg = res.background._bg
        res.pli = self
        res.hmmbuf.pli = res.pli._pli
        res.hmmbuf.om = om

        # --- CUDA runtime ---------------------------------------------------

        with nogil:
            # Initialize profile LUTs at least once
            libcuhmm.oprofile.optProfileInit(self.slot._slot.dev)
            # make sure the pipeline is set to search mode and ready for a new HMM
            self._pli.mode = p7_pipemodes_e.p7_SEARCH_SEQS
            self._pli.nseqs = 0
            # move oprofile to the CUDA device and process sequences on the GPU
            _hmm_buffer_convert_single(&res.hmmbuf, self._cuhmms)
            if SearchTargets is CUDADigitalSequenceBlock:
                # GPU code
                CUDAPipeline._search_loop_gpu(
                    self.slot._slot,
                    sequences._cuseqs,
                    self._cuhmms.cuOP_h,
                    &res.hmmbuf,
                    sequences._length,
                    sequences._refs,
                    # NULL, #outinfo,
                    &res.res,
                )
            elif SearchTargets is SequenceFile:
                raise NotImplementedError("file targets are not supported by CUDA pipeline")
            else:
                raise NotImplementedError("Pipeline.search_hmm")

        # copy the optimized profile as the pipeline will need to do some 
        # in-place modifications to run the domain definition if any sequences
        # passed the pipeline filters
        if res.res.nseq > 0:
            if SearchQuery is OptimizedProfile:
                res.om = query.copy()
            else:
                res.om = self.opt.copy()
            res.hmmbuf.om = res.om._om

        assert res.hits is not None
        return res

    cpdef TopHits search_hmm(
        self,
        SearchQuery query,
        SearchTargets sequences
    ):
        """
        Run the pipeline using a query HMM against a sequence database.

        Arguments:
            query (`HMM`, `Profile` or `OptimizedProfile`): The object to use
                to query the sequence database.
            sequences (`~pyhmmer_cuda.cuda.CUDADigitalSequenceBlock`): The 
                target sequences to query with the HMM, pre-loaded in memory
                in a CUDA-compatible buffer.

        Returns:
            `~pyhmmer.plan7.TopHits`: the hits found in the sequence database.

        Raises:
            `ValueError`: When the pipeline is configured to use model-specific
                reporting thresholds but the `HMM` query doesn't have the right
                cutoffs available.
            `~pyhmmer.errors.AlphabetMismatch`: When the alphabet of the
                current pipeline does not match the alphabet of the given
                HMM.

        Hint:
            This method corresponds to running ``hmmsearch`` with the
            ``query`` HMM against the ``sequences`` database.

        """
        cdef _PartialSearchResult res
        res = self._search_hmm_gpu(query, sequences)
        return res.finish()

    # ---

    @staticmethod
    cdef int _search_loop_gpu(
        slotInfo_t* sinfo,
        cudaSeqData_t *cuseqs,
        oprofile_t *cuOP_h,
        hmmBuffer_t *hmm,
        int nseq,
        ESL_SQ **seqs,
        partialResult_t* res,
    ) except 1 nogil:
        """Run the low-level search loop while the GIL is released.
        """
        cdef long long int  npass
        cdef long long int  xmxBufLen
        cdef size_t         xmx_sz
        cdef ESL_SQ**       seqs_compact
        cdef float*         fwdPassScr
        cdef unsigned char* bckHasOwnScale
        cdef long long int* xmxOff
        cdef long long int  xlen
        cdef float*         fwdXmxBuf
        cdef float*         bckXmxBuf
        cdef int            status
        cdef int            dev             = sinfo.dev
        cdef cuFilterCtx_t* ctx             = sinfo.ctx
        cdef cudaStream_t   stream          = sinfo.stream

        # configure the pipeline for the current HMM
        status = libhmmer.p7_pipeline.p7_pli_NewModel(hmm.pli, hmm.om, hmm.bg)
        if status == libeasel.eslEINVAL:
            Pipeline._missing_cutoffs(hmm.pli, hmm.om)
        elif status != libeasel.eslOK:
            raise UnexpectedError(status, "p7_pli_NewModel")

        # early exit when there is nothing to process
        if nseq == 0:
            return 0

        # copy profile to device
        _check_cuda(cuda.bindings.cyruntime.cudaSetDevice(dev))
        libcuhmm.oprofile.optProfileHostToDev(dev, cuOP_h, sinfo.cuOP_d, stream)
        ##printf("total profile memory on device: %i\n", sinfo->cuOP_d->totalMem_sz);
        #printf("%d: launching kernel on GPU %d!\n", omp_get_thread_num(), dev);

        # wait for sequence buffer prefetch;
        # this is not strictly necessary as if a transfer hasn't
        # concluded the final parts will be fetched from host mem
        for i in range(cuseqs.ndev):
            if cuseqs.devs[i] == dev:
                _check_cuda(cuda.bindings.cyruntime.cudaStreamSynchronize(cuseqs.stream[i]))
                break

        # call cuda kernels on (cuseqs->[nseq, offs_d, seqs_d], cuOP_d)
        cuMSVFilter( ctx, sinfo.cuOP_d, hmm.pli.F1, nseq, cuseqs.seqOff_m, cuseqs.seqBuf_m, stream)
        cuBiasFilter(ctx, sinfo.cuOP_d, hmm.pli.F1,       cuseqs.seqOff_m, cuseqs.seqBuf_m, stream)
        cuVitFilter( ctx, sinfo.cuOP_d, hmm.pli.F2,       cuseqs.seqOff_m, cuseqs.seqBuf_m, stream)
        cuFwdFilter( ctx, sinfo.cuOP_d, hmm.pli.F3,       cuseqs.seqOff_m, cuseqs.seqBuf_m, stream)
        cuBckFilter( ctx, sinfo.cuOP_d,           cuseqs.seqOff_m, cuseqs.seqBuf_m, stream)


        npass = ctx.fwdPassNum_h[0]
        # g_do_proc_cpu_work always 1 unless we are timing a run with I/O, buffer prep and GPU processing only
        if g_do_proc_cpu_work and npass > 0:
            # copy xmx offsets of passed sequences
            _check_cuda(cuda.bindings.cyruntime.cudaMemcpyAsync(
                sinfo.xmxOff_h,
                ctx.fwdXmxOff_d,
                sizeof(long long int)*(npass+1),
                cudaMemcpyKind.cudaMemcpyDeviceToHost,
                stream
            ))

            _check_cuda(cuda.bindings.cyruntime.cudaStreamSynchronize(stream))

            # copy back info of passed sequences:
            # * indices
            # * fwd scores
            # * bckHasOwnScale_h
            _check_cuda(cuda.bindings.cyruntime.cudaMemcpyAsync(
                sinfo.fwdPassInd_h,
                ctx.fwdPassInd_d,
                sizeof(long long int)*npass,
                cudaMemcpyKind.cudaMemcpyDeviceToHost,
                stream
            ))
            _check_cuda(cuda.bindings.cyruntime.cudaMemcpyAsync(
                sinfo.fwdPassScr_h,
                ctx.fwdPassScr_d,
                sizeof(float)*npass,
                cudaMemcpyKind.cudaMemcpyDeviceToHost,
                stream
            ))
            _check_cuda(cuda.bindings.cyruntime.cudaMemcpyAsync(
                sinfo.bckHasOwnScale_h,
                ctx.bckHasOwnScale_d,
                sizeof(unsigned char)*npass,
                cudaMemcpyKind.cudaMemcpyDeviceToHost,
                stream
            ))

            xmxBufLen = sinfo.xmxOff_h[npass]

            xmx_sz = sizeof(float)*xmxBufLen
            if xmx_sz > sinfo.xmxBuf_alloc:
                _check_cuda(cuda.bindings.cyruntime.cudaFreeHost(sinfo.fwdXmxBuf_h))
                _check_cuda(cuda.bindings.cyruntime.cudaFreeHost(sinfo.bckXmxBuf_h))
                sinfo.xmxBuf_alloc = xmx_sz
                _check_cuda(cuda.bindings.cyruntime.cudaMallocHost(<void**>&sinfo.fwdXmxBuf_h, sinfo.xmxBuf_alloc));
                _check_cuda(cuda.bindings.cyruntime.cudaMallocHost(<void**>&sinfo.bckXmxBuf_h, sinfo.xmxBuf_alloc));

            # copy xmx buffers of passed sequences
            _check_cuda(cuda.bindings.cyruntime.cudaMemcpyAsync(
                sinfo.fwdXmxBuf_h,
                ctx.fwdXmxBuf_d,
                sizeof(float)*xmxBufLen,
                cudaMemcpyKind.cudaMemcpyDeviceToHost,
                stream
            ))
            _check_cuda(cuda.bindings.cyruntime.cudaMemcpyAsync(
                sinfo.bckXmxBuf_h,
                ctx.bckXmxBuf_d,
                sizeof(float)*xmxBufLen,
                cudaMemcpyKind.cudaMemcpyDeviceToHost,
                stream
            ))

            _check_cuda(cuda.bindings.cyruntime.cudaStreamSynchronize(stream))

            # copy passed sequences data back on cpu in the
            # buffers of the corresponding ESL_SQ structures

            seqs_compact = <ESL_SQ**> malloc(sizeof(ESL_SQ*)*npass)
            fwdPassScr = <float*> malloc(sizeof(float)*npass)
            bckHasOwnScale = <unsigned char*> malloc(sizeof(unsigned char)*npass)

            xmxOff = <long long int*> malloc(sizeof(long long int)*(npass+1))

            memcpy(fwdPassScr, sinfo.fwdPassScr_h, sizeof(float)*npass)
            memcpy(bckHasOwnScale, sinfo.bckHasOwnScale_h, sizeof(unsigned char)*npass)
            memcpy(xmxOff, sinfo.xmxOff_h, sizeof(long long int)*(npass+1))

            for j in range(npass):
                seqs_compact[j] = seqs[sinfo.fwdPassInd_h[j]]
                #printf("fwdPassInd_h[%i] = %i | fwdPassScr[%i] = %f\n", j, sinfo->fwdPassInd_h[j], j, fwdPassScr[j]);

            xlen = sinfo.xmxOff_h[npass]

            fwdXmxBuf = <float*> malloc(sizeof(float)*xlen)
            bckXmxBuf = <float*> malloc(sizeof(float)*xlen)

            memcpy(fwdXmxBuf, sinfo.fwdXmxBuf_h, sizeof(float)*xlen)
            memcpy(bckXmxBuf, sinfo.bckXmxBuf_h, sizeof(float)*xlen)

            # interrupt state here
            res.nseq = npass
            res.seqs_compact = seqs_compact
            res.fwdPassScr = fwdPassScr
            res.bckHasOwnScale = bckHasOwnScale
            res.xmxOff = xmxOff
            res.fwdXmxBuf = fwdXmxBuf
            res.bckXmxBuf = bckXmxBuf

        # update bookeeping in the pipeline without allocating a new one
        openmp.omp_set_lock(&hmm.merge_lock)
        hmm.pli.n_past_msv  += ctx.msvPassNum_h[0]
        hmm.pli.n_past_bias += ctx.biasPassNum_h[0]
        hmm.pli.n_past_vit  += ctx.vitPassNum_h[0]
        hmm.pli.n_past_fwd  += ctx.fwdPassNum_h[0]
        hmm.pli.nseqs += nseq
        hmm.pli.nres  += cuseqs.seqOff_m[nseq]
        if hmm.pli.Z_setby == libhmmer.p7_pipeline.p7_zsetby_e.p7_ZSETBY_NTARGETS:
            hmm.pli.Z += nseq
        openmp.omp_unset_lock(&hmm.merge_lock)

        # Return 0 to indicate success
        return 0

    cpdef TopHits scan_seq(
        self,
        DigitalSequence query,
        object targets,
    ):
        raise NotImplementedError("CUDAPipeline.scan_Seq")


cdef class CUDADigitalSequenceBlock(DigitalSequenceBlock):
    cdef cudaSeqData_t* _cuseqs

    def __init__(self, Alphabet alphabet not None, object iterable = (), *, devices=[0]):
        super().__init__(alphabet, iterable)

        cdef size_t i
        cdef int[PYHMMER_COMPILE_TIME_MAX_GPUS] devs
        cdef int ndev = len(devices)
        cdef size_t tlen = self.total_length()

        if ndev < 1:
            raise ValueError(f"no CUDA device requested")
        if ndev >= PYHMMER_COMPILE_TIME_MAX_GPUS:
            raise ValueError(f"too many devices requested (max {PYHMMER_COMPILE_TIME_MAX_GPUS!r})")
        for i, d in enumerate(devices):
            devs[i] = d

        # allocate CUDA buffer
        self._cuseqs = libcuhmm.cu_hpc_utils.getCudaSeqbuf(
            ndev,
            devs,
            self._length,
            (tlen + (self._length - 1)) / self._length,
        )
        if self._cuseqs is NULL:
            raise AllocationError("cudaSeqData_t", sizeof(cudaSeqData_t))

        # serialize sequences into CUDA buffer
        with nogil:
            libcuhmm.cu_hpc_utils.seq_buffer_concat(
                self._length,
                tlen,
                self._refs,
                self._cuseqs
            )
            for i in range(self._cuseqs.ndev):
                _check_cuda(cuda.bindings.cyruntime.cudaStreamSynchronize(self._cuseqs.stream[i]));


cdef class CUDASlot:
    cdef slotInfo_t* _slot
    cdef readonly CUDASlotPool pool

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        libcuhmm.cu_slot.slotPut(self._slot, self.pool._pool)
        self._slot = NULL


cdef class CUDASlotPool:

    cdef slotPool_t* _pool
    cdef int[PYHMMER_COMPILE_TIME_MAX_GPUS] _devices
    cdef int _num_devices

    def __cinit__(self):
        self._pool = NULL

    def __init__(
        self,
        devices=[0],
        *,
        nstream=6,
        seq_buffer_len=20000,
    ):
        self._num_devices = len(devices)
        if self._num_devices == 0:
            raise ValueError(f"no devices given")

        for i, d in enumerate(devices):
            self._devices[i] = d

        for i in range(self._num_devices):
            _check_cuda(cuda.bindings.cyruntime.cudaSetDevice(self._devices[i]))
            _check_cuda(cuda.bindings.cyruntime.cudaSetDeviceFlags(cuda.bindings.cyruntime.cudaDeviceScheduleBlockingSync))

        libcuhmm.cu_slot.slotPoolDestroy(self._pool)
        self._pool = libcuhmm.cu_slot.slotPoolCreate(
            self._num_devices,
            self._devices,
            nstream,
            seq_buffer_len,
            INITIAL_SEQLEN_ALLOC_SIZE,
            INITIAL_DEV_OPROFILE_SIZE,
        )
        if self._pool is NULL:
            raise RuntimeError("failed to create slot pool")

    def __dealloc__(self):
        libcuhmm.cu_slot.slotPoolDestroy(self._pool)
        self._pool = NULL

    cpdef CUDASlot get(self, int node = 0):
        cdef CUDASlot slot = CUDASlot.__new__(CUDASlot)
        slot._slot = libcuhmm.cu_slot.slotGet(node, self._pool)
        assert slot._slot
        slot.pool = self
        return slot

# --- Initialization code ----------------------------------------------------

# Init HMMER
p7_FLogsumInit()

g_work_counter = 0
g_do_proc_work = 1
g_do_proc_cpu_work = 1
g_do_proc_cpu_work_final = 1

