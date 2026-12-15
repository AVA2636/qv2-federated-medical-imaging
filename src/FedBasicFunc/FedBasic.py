"""Dataset dispatch for the qV2 trainer."""

from FedBasicFunc.Data.FedData import *
from FedBasicFunc.Models.SegmentationModel import SegmentationModel
from FedMethods.FedMethods import QV2Trainer


PUBLIC_DATASETS = {
    'polyp': (DataCVC, DataKVA),
    'fundus': (DataFundusCHASEDB1, DataFundusDRIVE, DataFundusSTARE),
    'isic': (DataISICA, DataISICB, DataISICC, DataISICD),
}


class Train:
    """Construct and run qV2 on one supported dataset."""

    def __init__(self, args):
        data_list = list(PUBLIC_DATASETS[args.public_dataset])
        if args.public_dataset == 'polyp':
            data_list = [
                dataset for enabled, dataset in (
                    (args.cvc, DataCVC),
                    (args.kva, DataKVA),
                ) if enabled
            ]

        self.alg = QV2Trainer(data_list, SegmentationModel, args)

    def train(self):
        self.alg.train()
