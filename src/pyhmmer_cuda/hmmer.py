import collections

import psutil

from pyhmmer.easel import SequenceFile, DigitalSequenceBlock
from pyhmmer.hmmer._hmmsearch import _SEARCHThread, _SEARCHDispatcher
from pyhmmer.utils import peekable
from .cuda import CUDAPipeline, CUDASlotPool, CUDADigitalSequenceBlock


class _SEARCHThreadCUDA(_SEARCHThread):
    pipeline_class = CUDAPipeline


class _CUDASEARCHDispatcher(_SEARCHDispatcher):

    def __init__(
        self,
        queries: typing.Iterable[_Q],
        targets: _T,
        cpus: int = 0,
        callback: typing.Optional[typing.Callable[[_Q, int], None]] = None,
        builder: typing.Optional[Builder] = None,
        timeout: int = 1,
        **options,  # type: Unpack[PipelineOptions]
    ) -> None:
        super().__init__(
            queries,
            targets,
            cpus,
            callback,
            builder,
            timeout,
            backend="threading",
            **options
        )

        self.slot_pool = CUDASlotPool(nstream=self.cpus, seq_buffer_len=len(targets))

    def _new_worker(
        self,
        query_queue: "queue.Queue[Optional[_BaseChore[_SEARCHQueryType, TopHits[_SEARCHQueryType]]]]",
        query_count: "multiprocessing.Value[int]",  # type: ignore
        kill_switch: threading.Event,
    ) -> _SEARCHWorker:
        if isinstance(self.targets, SequenceFile):
            raise NotImplementedError("unsupported query type")
        options = { "slot": self.slot_pool.get(), **self.options }
        return _SEARCHThreadCUDA(
            targets=self.targets,
            query_queue=query_queue,
            query_count=query_count,
            kill_switch=kill_switch,
            callback=self.callback,
            options=options,
            builder=self.builder,
        )


def hmmsearch(
    queries: typing.Union[_P, Iterable[_P]],
    sequences: Iterable[DigitalSequence],
    *,
    cpus: int = 0,
    callback: Optional[Callable[[_P, int], None]] = None,
    # backend: "BACKEND" = "threading",
    # parallel: Optional["PARALLEL"] = None,
    **options,  # type: Unpack[PipelineOptions]
) -> typing.Iterator["TopHits[_P]"]:
    cpus = cpus if cpus > 0 else 2*psutil.cpu_count(logical=False) or os.cpu_count() or 1
    alphabet = options.get("alphabet")

    if not isinstance(queries, collections.abc.Iterable):
        queries = (queries,)

    if isinstance(sequences, SequenceFile):
        raise NotImplementedError
    elif isinstance(sequences, DigitalSequenceBlock):
        alphabet = alphabet or sequences.alphabet
        targets = sequences
        if isinstance(sequences, CUDADigitalSequenceBlock):
            targets = sequences
        else:
            targets = CUDADigitalSequenceBlock(alphabet, sequences)
    else:
        queries = peekable(queries)
        try:
            alphabet = alphabet or queries.peek().alphabet or Alphabet.amino()
            targets = CUDADigitalSequenceBlock(alphabet, sequences)
        except StopIteration:
            alphabet = alphabet or Alphabet.amino()
            targets = CUDADigitalSequenceBlock(alphabet)

    # start the dispatcher
    if "alphabet" not in options:
        options["alphabet"] = alphabet
    dispatcher = _CUDASEARCHDispatcher(
        queries=queries,
        targets=targets,  # type: ignore
        cpus=cpus,
        callback=callback,  # type: ignore
        builder=None,
        **options,
    )
    return dispatcher.run()  # type: ignore
