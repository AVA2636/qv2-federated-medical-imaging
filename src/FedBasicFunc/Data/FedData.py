"""Public federated segmentation datasets supported by qV2."""

from FedBasicFunc.Data.DataCVC import DataCVC
from FedBasicFunc.Data.DataKVA import DataKVA
from FedBasicFunc.Data.DataFundus import (
    DataFundusCHASEDB1,
    DataFundusDRIVE,
    DataFundusSTARE,
)
from FedBasicFunc.Data.DataISIC import DataISICA, DataISICB, DataISICC, DataISICD

__all__ = [name for name in globals() if name.startswith('Data')]
