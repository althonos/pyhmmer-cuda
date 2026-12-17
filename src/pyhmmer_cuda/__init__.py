# NOTE(@althonos): This needs to stay on top of every other import to ensure
#                  that PyHMMER dynamic libraries (`libeasel`, `libhmmer`) are
#                  loaded first and therefore added to the linker table: then
#                  when `pyhmmer_cuda._lib` is loaded, it will load the Cython
#                  extensions which links `libeasel` and `libhmmer`, but won't 
#                  have to resolve them because they will have been loaded already. 
from pyhmmer import errors, easel, plan7
from cuda.bindings import cyruntime

from . import cuda
from . import hmmer

del errors
del easel
del plan7

__author__ = "Martin Larralde <martin.larralde@embl.de>"
__license__ = "MIT"

