"""Dataset and method dispatch for the public qV2 release."""

from FedBasicFunc.Data.FedData import *
from FedBasicFunc.Models.FedAvgModel import FedAvgModel
from FedMethods.FedMethods import (
    FedAvgOOD_Weighted_Public_REx,
    FedAvgTrainPublic,
    QV2TrainPublic,
)


PUBLIC_DATASETS = {
    'polyp': (DataCVC, DataKVA),
    'fundus': (DataFundusCHASEDB1, DataFundusDRIVE, DataFundusSTARE),
    'cervical': (DataCervicalA, DataCervicalB, DataCervicalC, DataCervicalD),
    'prostate': (
        DataProstateBIDMC,
        DataProstateBMC,
        DataProstateHK,
        DataProstateI2CVB,
        DataProstateRUNMC,
        DataProstateUCL,
    ),
    'isic': (DataISICA, DataISICB, DataISICC, DataISICD),
}


class Train:
    """Construct and run one of the three comparable public methods."""

    def __init__(self, args):
        data_list = list(PUBLIC_DATASETS[args.public_dataset])
        if args.public_dataset == 'polyp':
            data_list = [
                dataset for enabled, dataset in (
                    (args.cvc, DataCVC),
                    (args.kva, DataKVA),
                ) if enabled
            ]

        if args.alg == 'fedavg':
            algorithm = FedAvgTrainPublic
        elif args.alg == 'flexfair':
            algorithm = FedAvgOOD_Weighted_Public_REx
        elif args.alg == 'qv2':
            algorithm = QV2TrainPublic
        else:
            raise ValueError(f'unsupported algorithm: {args.alg}')
        self.alg = algorithm(data_list, FedAvgModel, args)

    def train(self):
        self.alg.train()
