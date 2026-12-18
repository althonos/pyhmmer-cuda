# 🐍🟡♦️🟦 PyHMMER-CUDA [![Stars](https://img.shields.io/github/stars/althonos/pyhmmer-cuda.svg?style=social&maxAge=3600&label=Star)](https://github.com/althonos/pyhmmer-cuda/stargazers)

*[PyHMMER](https://pyhmmer.readthedocs.io) add-on to run the core [HMMER](https://hmmer.org) pipeline on [CUDA](https://developer.nvidia.com/cuda) (based on [`cu_hpc_hmmer`](https://github.com/NVIDIA/cu_hpc_hmmer)).*

<!-- [![Actions](https://img.shields.io/github/actions/workflow/status/althonos/pyhmmer/test.yml?branch=master&logo=github&style=flat-square&maxAge=300)](https://github.com/althonos/pyhmmer/actions)
[![Coverage](https://img.shields.io/codecov/c/gh/althonos/pyhmmer?logo=codecov&style=flat-square&maxAge=3600)](https://codecov.io/gh/althonos/pyhmmer/)
[![PyPI](https://img.shields.io/pypi/v/pyhmmer.svg?logo=pypi&style=flat-square&maxAge=3600)](https://pypi.org/project/pyhmmer)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/pyhmmer?logo=anaconda&style=flat-square&maxAge=3600)](https://anaconda.org/bioconda/pyhmmer)
[![AUR](https://img.shields.io/aur/version/python-pyhmmer?logo=archlinux&style=flat-square&maxAge=3600)](https://aur.archlinux.org/packages/python-pyhmmer)
[![Wheel](https://img.shields.io/pypi/wheel/pyhmmer.svg?style=flat-square&maxAge=3600)](https://pypi.org/project/pyhmmer/#files)
[![Python Versions](https://img.shields.io/pypi/pyversions/pyhmmer.svg?logo=python&style=flat-square&maxAge=3600)](https://pypi.org/project/pyhmmer/#files)
[![Python Implementations](https://img.shields.io/pypi/implementation/pyhmmer.svg?logo=python&style=flat-square&maxAge=3600&label=impl)](https://pypi.org/project/pyhmmer/#files)
[![License](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&maxAge=2678400)](https://choosealicense.com/licenses/mit/)
[![Source](https://img.shields.io/badge/source-GitHub-303030.svg?maxAge=2678400&style=flat-square)](https://github.com/althonos/pyhmmer/)
[![Mirror](https://img.shields.io/badge/mirror-EMBL-009f4d?style=flat-square&maxAge=2678400)](https://git.embl.de/larralde/pyhmmer/)
[![GitHub issues](https://img.shields.io/github/issues/althonos/pyhmmer.svg?style=flat-square&maxAge=600)](https://github.com/althonos/pyhmmer/issues)
[![Docs](https://img.shields.io/readthedocs/pyhmmer/latest?style=flat-square&maxAge=600)](https://pyhmmer.readthedocs.io)
[![Changelog](https://img.shields.io/badge/keep%20a-changelog-8A0707.svg?maxAge=2678400&style=flat-square)](https://github.com/althonos/pyhmmer/blob/master/CHANGELOG.md)
[![Downloads](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fpepy.tech%2Fprojects%2Fpyhmmer&search=downloaded%20(%5B0-9%2C.%20kM%5D%2B)%20times&replace=%241&style=flat-square&label=downloads&color=303f9f&cacheSeconds=86400)](https://pepy.tech/project/pyhmmer)
[![Paper](https://img.shields.io/badge/paper-Bioinformatics-teal.svg?style=flat-square&maxAge=3600)](https://doi.org/10.1093/bioinformatics/btad214)
[![Citations](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fbadge.dimensions.ai%2Fdetails%2Fid%2Fpub.1157360482&search=%3Cdiv%20class%3D%22count%22%3E(%5Cd*)%3C%2Fdiv%3E&replace=%241&style=flat-square&label=citations&cacheSeconds=3600)](https://badge.dimensions.ai/details/id/pub.1157360482) -->


## 🗺️ Overview

[HMMER](https://hmmer.org) is a biological sequence analysis tool that uses 
profile hidden Markov models to search for sequence homologs. HMMER3 is 
developed and maintained by the [Eddy/Rivas Laboratory](http://eddylab.org/) 
at Harvard University. Over its different versions its computational pipeline 
has been extremely well-optimized for CPUs using SIMD[\[1\]](#ref1), leaving little 
room for performance improvement without novel approaches. Over time, several 
implementations have been published to allow executing HMMER on accelerators 
such as FPGAs[\[2\]](#ref2) or GPUs[\[3\]](#ref3)[\[4\]](#ref4).

[Announced in November 2026](https://blogs.nvidia.com/blog/cuda-x-libraries-agents-accelerate-scientific-discovery/), 
NVIDIA publicly released [`cu_hpc_hmmer`](https://github.com/NVIDIA/cu_hpc_hmmer), 
a library by [Mauro Bisson](https://github.com/mauro-bis) which implements the 
most intensive steps of the HMMER pipeline as CUDA kernels, allowing `hmmsearch` 
operations to be executed optimally on servers, including multi-GPU or NUMA setups. 
The many-to-many dispatcher is implemented with OpenMP, based on a previous
[`hpc_hmmsearch`](https://github.com/Larofeticus/hpc_hmmsearch) CPU-only 
implementation by [William Arndt](https://github.com/Larofeticus).

This library, `pyhmmer-cuda`, provides a Python interface fully compatible with
[PyHMMER](https://pyhmmer.readthedocs.io) to support running analyses on CUDA devices. 
It uses Python threads rather than OpenMP to handle the many-to-many dispatch, and 
otherwise reuses the memory layouts, synchronization primitives and CUDA kernels
of `cu_hpc_hmmer`. It should behave well-enough for single-GPU consumer systems
and prove easy enough to install to benefit from CUDA-accelerated HMMER out-of-the-box.
For more complex server setups, `cu_hpc_hmmer` remains the preferable option.

*This library is still very experimental and has not been thoroughly tested, use with caution*.

### ✔ What works

- Loading data onto the CUDA devices ahead-of-time using a new
  `CUDADigitalSequenceBlock` subclass; it otherwise behaves like a 
  `DigitalSequenceBlock`.
- Using a `CUDAPipeline` to run the HMMER search loop on a `HMM` obtained
  from PyHMMER and using it to search sequences on a CUDA device.
- Using `hmmsearch` to run the many-to-many search pipeline on CUDA devices
  using multiple Python threads.

### ✘ What doesn't work (*yet*)

- Targets are not chunked so far: By default when running `CUDAPipeline.search_hmm` 
  or when using `pyhmmer_cuda.hmmer.hmmsearch` all sequences will be sent on the
  CUDA devices. If there are too many queries, it's the user's responsibility to
  split them across successive `hmmsearch` calls.
- Many-to-many comparisons are not handled as efficiently as in `cu_hpc_hmmer`, 
  where the post-processing for hits is shared between threads to reduced latency:
  in `pyhmmer-cuda`, each thread receives a single query HMM, copies it to the 
  CUDA device for that thread, launches the CUDA kernels, retrieves the results 
  and post-processes the hits. A more efficient solution would maintain two 
  independent thread pools, one for the GPU dispatch and one for the 
  CPU post-processing.
- HMMs are not grouped in the same buffer like in `cu_hpc_hmmer`; instead each
  `CUDAPipeline` maintains its own query buffer and its own device slot. This
  also means that there cannot be more active threads than device streams
  (unlike `cu_hpc_hmmer`).


## 🔧 Installing

`pyhmmer-cuda` can be built from source from the GitHub repository. This requires
the NVIDIA CUDA Compiler `nvcc`:
```console
$ pip install git+https://github.com/althonos/pyhmmer-cuda
```

The upstream code has been patched to support older versions of CUDA as well
(tested on CUDA architecture `75` and `120` with my own GPUs). By default, the 
package builds for  the ``native`` CUDA architecture. The CUDA architectures to 
build for can be controled by setting the `PYHMMER_CUDA_ARCHITECTURES` environment 
variable or the `cmake.define.PYHMMER_CUDA_ARCHITECTURES` config option to any value
[supported by CMake](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html).

## 🔖 Citation

PyHMMER is scientific software, with a
[published paper](https://doi.org/10.1093/bioinformatics/btad214)
in the [Bioinformatics](https://academic.oup.com/bioinformatics). Please
cite both [PyHMMER](https://doi.org/10.21105/joss.04296)
and [HMMER](http://hmmer.org) if you are using it in
an academic work, for instance as:

> PyHMMER (Larralde *et al.*, 2023), a Python library binding to HMMER (Eddy, 2011).

Detailed references are available on the [Publications page](https://pyhmmer.readthedocs.io/en/stable/guide/publications.html) of the
[online documentation](https://pyhmmer.readthedocs.io/).

<!-- 
## 📖 Documentation

A complete [API reference](https://pyhmmer.readthedocs.io/en/stable/api/) can
be found in the [online documentation](https://pyhmmer.readthedocs.io/), or
directly from the command line using
[`pydoc`](https://docs.python.org/3/library/pydoc.html):
```console
$ pydoc pyhmmer_cuda
``` -->

## 💡 Example

Just use `pyhmmer_cuda.hmmer.hmmsearch` instead of `pyhmmer.hmmer.hmmsearch`
to run `hmmsearch` with CUDA:

```python
import pyhmmer
import pyhmmer_cuda

with pyhmmer.easel.SequenceFile("pyhmmer/tests/data/seqs/938293.PRJEB85.HG003687.faa", digital=True) as seq_file:
    sequences = seq_file.read_block()

with pyhmmer.plan7.HMMFile("pyhmmer/tests/data/hmms/txt/t2pks.hmm") as hmm_file:
    for hits in pyhmmer_cuda.hmmer.hmmsearch(hmm_file, sequences, cpus=8):
      print(f"HMM {hits.query.name} found {len(hits)} hits in the target sequences")
```

The `cpus` parameter will also control the number of CUDA streams (***for now***).
By default, `pyhmmer_cuda` will attempt to use all *logical* cores 
(unlike `pyhmmer` which uses all *physical* cores) as reported by `psutil`.


## ⏱️ Benchmarks

To test on a real usecase, we compare the `hmmsearch` runs on a FASTA file 
containing 5,715 protein sequences extracted from the genome of 
*Pseudomonas aeruginosa PAO1* ([`NC_002516.2`](https://www.ncbi.nlm.nih.gov/nuccore/NC_002516.2))
with version 38.0 of the [Pfam](https://pfam.xfam.org/) HMM library containing
25,545 HMMs (loaded from binary format). Wall time average of 3 runs after a warm-up run.

| *threads* | HMMER (CPU) | PyHMMER (CPU) | CU-HPC-HMMER (GPU) | PyHMMER-CUDA (GPU) |
| --------- | ----------- | ------------- | ------------------ | ------------------ |
|     1     | 909.2s      | 811.7s        |                    | 225.4s             |
|     2     | 658.9s      | 473.1s        |                    | 131.9s             |
|     6     | 763.1s      | 215.2s        | 79.1s              | 83.5s              |
|    12     |             | 150.4s        | 69.2s              | 68.8s              |

Benchmarks were run on a [i7-1255U CPU](https://www.intel.com/content/www/us/en/products/sku/226259/intel-core-i71255u-processor-12m-cache-up-to-4-70-ghz/specifications.html) running @4.70 GHz with 12 logical cores, and a [NVIDIA T550 Laptop GPU](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/design-visualization/quadro-product-literature/quadro-ampere-linecard-us-nvidia-web.pdf)
with 1,024 CUDA cores and 4GB VRAM.


## 💭 Feedback

### ⚠️ Issue Tracker

Found a bug ? Have an enhancement request ? Head over to the [GitHub issue
tracker](https://github.com/althonos/pyhmmer-cuda/issues) if you need to report
or ask something. If you are filing in on a bug, please include as much
information as you can about the issue, and try to recreate the same bug
in a simple, easily reproducible situation.

<!-- ### 🏗️ Contributing

Contributions are more than welcome! See [`CONTRIBUTING.md`](https://github.com/althonos/pyhmmer-cuda/blob/master/CONTRIBUTING.md) for more details. -->

<!-- ## 🔍 See Also -->


## ⚖️ License

This library is provided under the [MIT License](https://choosealicense.com/licenses/mit/).
The `cu_hpc_hmmer` source is used and redistributed under the 
[BSD 3-clause](https://choosealicense.com/licenses/bsd-3-clause/) license.
See `vendor/cu_hpc_hmmer/NOTICE` for more information.

*This project is in no way affiliated, sponsored, or otherwise endorsed by
NVIDIA Corporation. NVIDIA and CUDA are trademarks and/or registered trademarks 
of NVIDIA Corporation in the U.S. and other countries. This software was 
developed by [Martin Larralde](https://github.com/althonos) during his 
post-doctoral research project at the [Idiap](https://www.idiap.ch/) in
the [Human-Centered Health AI](https://idiap.ch/en/research/groups/human-centered-health-ai) group.*

## 📚 References

- <a id="ref1">\[1\]</a> Eddy, Sean R. “Accelerated Profile HMM Searches.” *PLoS computational biology* vol. 7,10 (2011): e1002195. [doi:10.1371/journal.pcbi.1002195](https://doi.org/10.1371/journal.pcbi.1002195)
- <a id="ref2">\[2\]</a> Anderson, Tim, and Travis J Wheeler. “An FPGA-based hardware accelerator supporting sensitive sequence homology filtering with profile hidden Markov models.” *BMC Bioinformatics* vol. 25,1 247. 29 Jul. 2024. [doi:10.1186/s12859-024-05879-3](https://doi.org/10.1186/s12859-024-05879-3).
- <a id="ref3">\[3\]</a> Cheng, Lin, and Greg Butler. “Accelerating Search of Protein Sequence Databases Using CUDA-Enabled GPU.” Database Systems for Advanced Applications, edited by Matthias Renz et al., *Springer International Publishing*, 2015, pp. 279–98. Springer Link, [doi:10.1007/978-3-319-18120-2_17](https://doi.org/10.1007/978-3-319-18120-2_17).
- <a id="ref4">\[4\]</a> Jiang, Hanyu, and Narayan Ganesan. “CUDAMPF: a multi-tiered parallel framework for accelerating protein sequence search in HMMER on CUDA-enabled GPU.” *BMC Bioinformatics* Vol. 17 106. 27 Feb. 2016. [doi:10.1186/s12859-016-0946-4](https://doi.org/10.1186/s12859-016-0946-4).
