# coding: utf-8
# cython: language_level=3

# --- C imports --------------------------------------------------------------

cimport libeasel
cimport libhmmer.p7_bg
cimport libhmmer.p7_pipeline
cimport libhmmer.p7_profile
cimport libhmmer.p7_tophits
cimport libhmmer.impl.p7_oprofile
from libeasel.sq cimport ESL_SQ
from libhmmer.p7_bg cimport P7_BG
from libhmmer.p7_pipeline cimport P7_PIPELINE, p7_pipemodes_e, p7_zsetby_e, p7_strands_e, p7_complementarity_e
from libhmmer.p7_hit cimport p7_hitflags_e, P7_HIT
from libhmmer.p7_tophits cimport P7_TOPHITS
from libhmmer.impl.p7_oprofile cimport P7_OPROFILE

from pyhmmer.easel cimport (
    Alphabet,
    DigitalSequence,
    DigitalSequenceBlock,
    SequenceFile,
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

# --- Python imports ---------------------------------------------------------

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
    DigitalSequenceBlock

ctypedef fused SearchQuery:
    HMM
    Profile
    OptimizedProfile

# ---

cdef size_t   HMMER_TARGET_LIMIT = 100000


# ---


cdef extern from "hpc_globals.h" nogil:

    ctypedef struct hmmBuffer_t:
        P7_BG *bg
        P7_PIPELINE *pli
        P7_TOPHITS *th
        P7_OPROFILE *om
        # omp_lock_t merge_lock



# ---

cdef class CUDAPipeline(Pipeline):

    M_HINT = 100         # default model size
    L_HINT = 100         # default sequence size

    def __init__(
        self,
        Alphabet alphabet,
        Background background = None,
        *,

        **kwargs,
    ):
        super().__init__(
            alphabet,
            background,
            **kwargs
        )

    # --- Utils --------------------------------------------------------------

    # cdef int _save_cutoff_parameters(self) except 1:
    #     assert self._pli != NULL
    #     self._cutoff_save = {
    #         "T": self._pli.T,
    #         "domT": self._pli.domT,
    #         "by_E": self._pli.by_E,
    #         "dom_by_E": self._pli.dom_by_E,
    #         "incT": self._pli.incT,
    #         "incdomT": self._pli.incdomT,
    #         "inc_by_E": self._pli.inc_by_E,
    #         "incdom_by_E": self._pli.incdom_by_E,
    #     }
    #     return 0

    # cdef int _restore_cutoff_parameters(self) except 1:
    #     assert self._pli != NULL
    #     self._pli.T = self._cutoff_save['T']
    #     self._pli.domT = self._cutoff_save['domT']
    #     self._pli.by_E = self._cutoff_save['by_E']
    #     self._pli.dom_by_E = self._cutoff_save['dom_by_E']
    #     self._pli.incT = self._cutoff_save['incT']
    #     self._pli.incdomT = self._cutoff_save['incdomT']
    #     self._pli.inc_by_E = self._cutoff_save['inc_by_E']
    #     self._pli.incdom_by_E = self._cutoff_save['incdom_by_E']

    cdef P7_OPROFILE* _get_om_from_query(self, SearchQuery query, int L = L_HINT) except NULL:
        assert self._pli != NULL

        if SearchQuery is OptimizedProfile:
            return (<OptimizedProfile> query)._om

        if SearchQuery is HMM:
            # reallocate the profile if it is too small, otherwise just clear it
            if self.profile._gm.allocM < query.M:
                libhmmer.p7_profile.p7_profile_Destroy(self.profile._gm)
                self.profile._gm = libhmmer.p7_profile.p7_profile_Create(query.M, self.alphabet._abc)
                if self.profile._gm == NULL:
                    raise AllocationError("P7_PROFILE", sizeof(P7_OPROFILE))
            else:
                self.profile.clear()
            # configure the profile from the query HMM
            self.profile.configure(<HMM> query, self.background, L)
            # use the local profile as a query
            return self._get_om_from_query[Profile](self.profile, L=L)

        if SearchQuery is Profile:
            # reallocate the optimized profile if it is too small
            if self.opt._om.allocM < query.M:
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

    cpdef list arguments(self):
        raise NotImplementedError("CUDAPipeline.arguments")

    cpdef void clear(self):
        """Reset the pipeline to its default state.
        """
        super().clear()

    cpdef TopHits search_hmm(
        self,
        SearchQuery query,
        SearchTargets sequences
    ):
        assert self._pli != NULL

        cdef size_t       L
        cdef str          ty
        cdef int          status
        cdef int          allocM
        cdef P7_OPROFILE* om     = NULL
        cdef TopHits      hits   = TopHits(query)

        # --- Check objects ----------------------------------------------------

        # check that the sequence file is in digital mode
        if SearchTargets is SequenceFile:
            raise NotImplementedError("file targets are not supported by CUDA pipeline")

        # check that all alphabets are consistent
        if not self.alphabet._eq(query.alphabet):
            raise AlphabetMismatch(self.alphabet, query.alphabet)
        if not self.alphabet._eq(sequences.alphabet):
            raise AlphabetMismatch(self.alphabet, sequences.alphabet)
        # get a length estimate for profile configuration
        if SearchTargets is DigitalSequenceBlock:
            L = self.L_HINT if not sequences else sequences._refs[0].L
            if sequences and len(sequences.largest()) > HMMER_TARGET_LIMIT:
               raise ValueError(f"sequence length over comparison pipeline limit ({HMMER_TARGET_LIMIT})")
        else:
            L = self.L_HINT
        # get the optimized profile from the query
        if SearchQuery is HMM:
            om = self._get_om_from_query[HMM](query, L=L)
        elif SearchQuery is Profile:
            om = self._get_om_from_query[Profile](query, L=L)
        elif SearchQuery is OptimizedProfile:
            om = self._get_om_from_query[OptimizedProfile](query, L=L)

        # --- Check objects ----------------------------------------------------

        # with nogil:
        #     # make sure the pipeline is set to search mode and ready for a new HMM
        #     self._pli.mode = p7_pipemodes_e.p7_SEARCH_SEQS
        #     self._pli.nseqs = 0
        #     # run the search loop on all database sequences while recycling memory
        #     if SearchTargets is DigitalSequenceBlock:
        #         CUDAPipeline._search_loop(
        #             self._pli,
        #             om,
        #             self.background._bg,
        #             <const ESL_SQ**> sequences._refs,
        #             sequences._length,
        #             hits._th,
        #         )
        #     elif SearchTargets is SequenceFile:
        #         raise NotImplementedError("file targets are not supported by CUDA pipeline")
        #     else:
        #         raise NotImplementedError("Pipeline.search_hmm")
        #     # sort hits and set bookkeeping attributes
        #     hits._sort_by_key()
        #     hits._threshold(self)

        # record the query metadata
        hits._query = query
        hits._empty = False
        # return the hits
        return hits

    @staticmethod
    cdef int _search_loop(
              P7_PIPELINE* pli,
              P7_OPROFILE* om,
              P7_BG*       bg,
        const ESL_SQ**     sq,
        const size_t       n_targets,
              P7_TOPHITS*  th,

    ) except 1 nogil:
        """Run the low-level search loop while the GIL is released.

        Arguments:
            pli (``P7_PIPELINE*``): A raw pointer to the pipeline underlying
                the `Pipeline` object running the search.
            om (``P7_OPROFILE*``): A raw pointer to the optimized profile
                being used to query the pipeline.
            bg (``P7_BG*``): A raw pointer to the background model used to
                compute the p-value and E-value for each alignment.
            sq (``ESL_SQ**``): An array of pointers to the target sequences
                being queried.
            n_targets (``size_t``): The number of target sequences inside the
                ``sq`` array.
            th (``P7_TOPHITS*``): A raw pointer to the hits underlying the
                `TopHits` object storing the results.

        """
        cdef int    status
        cdef size_t t

        # configure the pipeline for the current HMM
        status = libhmmer.p7_pipeline.p7_pli_NewModel(pli, om, bg)
        if status == libeasel.eslEINVAL:
            Pipeline._missing_cutoffs(pli, om)
        elif status != libeasel.eslOK:
            raise UnexpectedError(status, "p7_pli_NewModel")

        # # run the inner loop on all sequences
        # for t in range(n_targets):
        #     # configure the profile, background and pipeline for the new sequence
        #     status = libhmmer.p7_pipeline.p7_pli_NewSeq(pli, sq[t])
        #     if status != libeasel.eslOK:
        #         raise UnexpectedError(status, "p7_pli_NewSeq")
        #     status = libhmmer.p7_bg.p7_bg_SetLength(bg, sq[t].n)
        #     if status != libeasel.eslOK:
        #         raise UnexpectedError(status, "p7_bg_SetLength")
        #     status = libhmmer.impl.p7_oprofile.p7_oprofile_ReconfigLength(om, sq[t].n)
        #     if status != libeasel.eslOK:
        #         raise UnexpectedError(status, "p7_oprofile_ReconfigLength")
        #     # run the pipeline on the target sequence
        #     status = libhmmer.p7_pipeline.p7_Pipeline(pli, om, bg, sq[t], NULL, th)
        #     if status == libeasel.eslEINVAL:
        #         Pipeline._missing_cutoffs(pli, om)
        #     elif status == libeasel.eslERANGE:
        #         raise OverflowError("numerical overflow in the optimized vector implementation")
        #     elif status != libeasel.eslOK:
        #         raise UnexpectedError(status, "p7_Pipeline")
        #     # clear pipeline for reuse for next target
        #     libhmmer.p7_pipeline.p7_pipeline_Reuse(pli)

        # Return 0 to indicate success
        return 0

    cpdef TopHits scan_seq(
        self,
        DigitalSequence query,
        object targets,
    ):
        raise NotImplementedError("CUDAPipeline.scan_Seq")


def it_works():
    return False