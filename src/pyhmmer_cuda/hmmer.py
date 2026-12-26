import collections
import contextlib
import ctypes
import itertools
import queue
import threading
import multiprocessing

import psutil

from pyhmmer.easel import SequenceFile, DigitalSequenceBlock
from pyhmmer.plan7 import HMMPressedFile
from pyhmmer.hmmer._hmmsearch import _SEARCHThread, _SEARCHDispatcher
from pyhmmer.utils import peekable
from pyhmmer.hmmer._base import _ThreadChore
from .cuda import CUDAPipeline, CUDASlotPool, CUDADigitalSequenceBlock


class _SEARCHThreadCUDA(_SEARCHThread):
    pipeline_class = CUDAPipeline


class _SEARCHThreadCUDAGPU(_SEARCHThread):
    pipeline_class = CUDAPipeline

    def __init__(
        self,
        targets,
        query_queue,
        query_count,
        results_queue,
        kill_switch,
        callback,
        options,
        builder = None,
    ):
        super().__init__(
            targets=targets,
            query_queue=query_queue,
            query_count=query_count,
            kill_switch=kill_switch,
            callback=callback,
            options=options,
            builder=builder,
        )
        self.results_queue = results_queue

    def process(self, query):
        if self.pipeline is None:
            self.pipeline = self.pipeline_class(**self.pipeline_options)
        results = self.pipeline._search_hmm_gpu(query, self.targets)
        self.callback(query, self.query_count.value)  # type: ignore
        self.pipeline.clear()
        return results

    def run(self) -> None:
        while not self.is_killed():
            # attempt to get the next argument, with a timeout
            # so that the worker can periodically check if it has
            # been killed, even when no queries are available
            try:
                chore = self.query_queue.get(timeout=1)
            except queue.Empty:
                continue
            except BrokenPipeError:
                self.kill()
                break
            except ConnectionError:
                self.kill()
                break
            # check if arguments from the queue are a poison-pill (`None`),
            # in which case the thread will stop running
            if chore is None:
                break
            # process the query, making sure to capture any exception
            # and then mark the hits as "found" using a `threading.Event`
            try:
                chore.query = self.process(chore.query)
                self.results_queue.put(chore, timeout=1)
                # chore.complete(hits)
            except BaseException as exc:
                self.kill()
                chore.fail(exc)
        if isinstance(self.targets, (SequenceFile, HMMPressedFile)):
            self.targets.close()


class _SEARCHThreadCUDACPU(_SEARCHThread):
    pipeline_class = CUDAPipeline

    def __init__(
        self,
        targets,
        query_queue,
        query_count,
        results_queue,
        kill_switch,
        callback,
        options,
        builder = None,
    ):
        super().__init__(
            targets=targets,
            query_queue=query_queue,
            query_count=query_count,
            kill_switch=kill_switch,
            callback=callback,
            options=options,
            builder=builder,
        )
        self.results_queue = results_queue

    def process(self, query):
        hits = query.finish()
        return hits

    def run(self) -> None:
        while not self.is_killed():
            # attempt to get the next argument, with a timeout
            # so that the worker can periodically check if it has
            # been killed, even when no queries are available
            try:
                chore = self.results_queue.get(timeout=1)
            except queue.Empty:
                continue
            except BrokenPipeError:
                self.kill()
                break
            except ConnectionError:
                self.kill()
                break
            # check if arguments from the queue are a poison-pill (`None`),
            # in which case the thread will stop running
            if chore is None:
                break
            # process the query, making sure to capture any exception
            # and then mark the hits as "found" using a `threading.Event`
            try:
                hits = self.process(chore.query)
                chore.complete(hits)
            except BaseException as exc:
                self.kill()
                chore.fail(exc)
        if isinstance(self.targets, (SequenceFile, HMMPressedFile)):
            self.targets.close()


class _CUDASEARCHDispatcher(_SEARCHDispatcher):

    def __init__(
        self,
        queries: typing.Iterable[_Q],
        targets: _T,
        cpus: int = 0,
        streams: int = 6,
        devices: typing.Sequence[int] = [0],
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
        # make sure a positive number of CPUs is requested
        if streams <= 0:
            raise ValueError("`streams` must be strictly positive, not {!r}".format(streams))
        self.streams = streams
        self.slot_pool = CUDASlotPool(
            nstream=self.streams,
            seq_buffer_len=len(targets),
            devices=devices,
        )

    def _new_cpu_worker(
        self,
        query_queue,
        query_count,
        results_queue,
        kill_switch,
    ):
        if isinstance(self.targets, SequenceFile):
            raise NotImplementedError("unsupported query type")
        return _SEARCHThreadCUDACPU(
            targets=self.targets,
            query_queue=query_queue,
            query_count=query_count,
            results_queue=results_queue,
            kill_switch=kill_switch,
            callback=self.callback,
            options=self.options,
            builder=self.builder,
        )

    def _new_gpu_worker(
        self,
        query_queue,
        query_count,
        results_queue,
        kill_switch,
        slot,
    ):
        if isinstance(self.targets, SequenceFile):
            raise NotImplementedError("unsupported query type")
        options = { "slot": slot, **self.options }
        return _SEARCHThreadCUDAGPU(
            targets=self.targets,
            query_queue=query_queue,
            query_count=query_count,
            results_queue=results_queue,
            kill_switch=kill_switch,
            callback=self.callback,
            options=options,
            builder=self.builder,
        )

    def _new_worker(
        self,
        query_queue: "queue.Queue[Optional[_BaseChore[_SEARCHQueryType, TopHits[_SEARCHQueryType]]]]",
        query_count: "multiprocessing.Value[int]",  # type: ignore
        kill_switch: threading.Event,
    ) -> _SEARCHWorker:
        if isinstance(self.targets, SequenceFile):
            raise NotImplementedError
        else:
            targets = self.targets  # type: ignore
        options = { "slot": self.slot_pool.get(), **self.options }
        return _SEARCHThreadCUDA(
            targets=targets,
            query_queue=query_queue,
            query_count=query_count,
            kill_switch=kill_switch,
            callback=self.callback,
            options=options,
            builder=self.builder,
        )

    def _multi_threaded(self) -> typing.Iterator["TopHits[_SEARCHQueryType]"]:
        with contextlib.ExitStack() as ctx:
            # create the queues to pass the query objects around, as well as
            # atomic values that we use to synchronize the threads
            results: "typing.Deque[_BaseChore[_Q, _R]]" = collections.deque()
            # global event for quick exit
            kill_switch = threading.Event()
            # queue to send queries to GPU pool
            query_queue = queue.Queue(maxsize=2*self.streams)
            query_count = multiprocessing.Value(ctypes.c_ulong)  # type: ignore
            # queue to send partial results from GPU pool to CPU pool
            results_queue = queue.Queue()

            # create and launch one pipeline thread per GPU stream
            gpu_workers = []
            for _ in range(self.streams):
                slot = ctx.enter_context(self.slot_pool.get())
                worker = self._new_gpu_worker(query_queue, query_count, results_queue, kill_switch, slot)
                worker.start()
                gpu_workers.append(worker)

            # create and launch one domain definition thread per CPU
            cpu_workers = []
            for _ in range(self.cpus):
                worker = self._new_cpu_worker(query_queue, query_count, results_queue, kill_switch)
                worker.start()
                cpu_workers.append(worker)

            # catch exceptions to kill threads in the background before exiting
            try:
                # alternate between feeding queries to the threads and
                # yielding back results, if available. the priority is
                # given to filling the query queue, so that no worker
                # ever idles.
                for query in self.queries:
                    # prepare to add the next query to the queue
                    query_count.value += 1
                    chore = self._new_chore(query)
                    # attempt to add the query to the query queue,
                    # but use a timeout so that it doesn't deadlock
                    # if the background thread errored (which would
                    # set the kill switch), typically because the
                    # user-provided callback failed
                    while not kill_switch.is_set():
                        with contextlib.suppress(queue.Full):
                            query_queue.put(chore, timeout=self.timeout)  # <-- blocks if too many chores in queue
                            results.append(chore)
                            break
                    # aggressively wait for the result with a very short
                    # timeout, and exit the loop if the queue is not full
                    if results[0].available():
                        yield results[0].get()
                        results.popleft()
                # terminate and join the GPU workers
                for _ in gpu_workers:
                    query_queue.put(None)
                for worker in gpu_workers:
                    worker.join()  # type: ignore
                # terminate and join the CPU workers
                for _ in cpu_workers:
                    results_queue.put(None)
                for worker in cpu_workers:
                    worker.join()
                # yield all remaining results, in order
                while results:
                    result = results[0].get()  # <-- blocks until result is available
                    results.popleft()
                    yield result
            except BaseException as e:
                # make sure threads are killed to avoid being stuck,
                # e.g. after a KeyboardInterrupt, then re-raise
                try:
                    kill_switch.set()
                except queue.Full:
                    pass
                for worker in itertools.chain(gpu_workers, cpu_workers):
                    worker.join()  # type: ignore
                raise e


def hmmsearch(
    queries: typing.Union[_P, Iterable[_P]],
    sequences: Iterable[DigitalSequence],
    *,
    cpus: int = 0,
    streams: int = 6,
    devices: typing.Sequence[int] = [0],
    callback: Optional[Callable[[_P, int], None]] = None,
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
        if isinstance(sequences, CUDADigitalSequenceBlock) and set(sequences.devices) == set(devices):
            targets = sequences
        else:
            targets = CUDADigitalSequenceBlock(alphabet, sequences, devices=devices)
    else:
        queries = peekable(queries)
        try:
            alphabet = alphabet or queries.peek().alphabet or Alphabet.amino()
            targets = CUDADigitalSequenceBlock(alphabet, sequences, devices=devices)
        except StopIteration:
            alphabet = alphabet or Alphabet.amino()
            targets = CUDADigitalSequenceBlock(alphabet, devices=devices)

    # start the dispatcher
    if "alphabet" not in options:
        options["alphabet"] = alphabet
    dispatcher = _CUDASEARCHDispatcher(
        queries=queries,
        targets=targets,  # type: ignore
        cpus=cpus,
        streams=streams,
        callback=callback,  # type: ignore
        builder=None,
        **options,
    )
    return dispatcher.run()  # type: ignore
