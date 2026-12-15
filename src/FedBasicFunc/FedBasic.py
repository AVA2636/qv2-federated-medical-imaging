# Fed import
from FedMethods.FedMethods import *
from FedBasicFunc.Data.FedData import *
from FedMethods.Normal.Public.PerformanceFair import PerformanceFairTrainPublic
from FedMethods.Normal.Public.CSAGE import CSAGETrainPublic
from FedMethods.Normal.Public.FedLWR import FedLWRTrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFair import SPUFlexFairTrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV1 import SPUFlexFairV1TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import SPUFlexFairV2TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV21 import SPUFlexFairV21TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV22 import SPUFlexFairV22TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV23 import SPUFlexFairV23TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV24 import SPUFlexFairV24TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV3 import SPUFlexFairV3TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV4 import SPUFlexFairV4TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV5 import SPUFlexFairV5TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV6 import SPUFlexFairV6TrainPublic
from FedMethods.Fairness.Weighted.Public.EV1 import EV1TrainPublic
from FedMethods.Fairness.Weighted.Public.EV11 import EV11TrainPublic
from FedMethods.Fairness.Weighted.Public.EV12 import EV12TrainPublic
from FedMethods.Fairness.Weighted.Public.QV1 import QV1TrainPublic
from FedMethods.Fairness.Weighted.Public.QV2 import QV2TrainPublic
from FedMethods.Fairness.Weighted.Public.QV2S import QV2STrainPublic
from FedMethods.Fairness.Weighted.Public.QV2R import QV2RTrainPublic
from FedMethods.Fairness.Weighted.Public.QV2R2 import QV2R2TrainPublic
from FedMethods.Fairness.Weighted.Public.QV3 import QV3TrainPublic
from FedMethods.Fairness.Weighted.Public.QV4 import QV4TrainPublic
from FedMethods.Fairness.Weighted.Public.QV41 import QV41TrainPublic
from FedMethods.Fairness.Weighted.Public.AV1 import AV1TrainPublic
from FedMethods.Fairness.Weighted.Public.EV2 import EV2TrainPublic
from FedMethods.Fairness.Weighted.Public.EV3 import EV3TrainPublic
from FedMethods.Fairness.Weighted.Public.EV21 import EV21TrainPublic
from FedMethods.Fairness.Weighted.Public.NV import NVTrainPublic
from FedMethods.Fairness.Weighted.Public.NV2 import NV2TrainPublic
from FedMethods.Fairness.Weighted.Public.NV3 import NV3TrainPublic
# from FedBasicFunc.Models.FedAvgModelForMixup import FedAvgModelForMixup

class Train(object):
    def __init__(self, args):

        # data
        DataList = []
        if args.use_private_dataset:
            if args.shengfuyou:
                DataList.append(DataShengfuyou)
            if args.newzhongda:
                DataList.append(DataNewZhongda)
            if args.newzhongyi:
                DataList.append(DataNewZhongyi)
            if args.newzhongzhong:
                DataList.append(DataNewZhongzhong)
        elif args.use_public_dataset:
            if getattr(args, 'public_dataset', 'polyp') == 'fundus':
                DataList.extend([
                    DataFundusCHASEDB1,
                    DataFundusDRIVE,
                    DataFundusSTARE,
                ])
            elif getattr(args, 'public_dataset', 'polyp') == 'cervical':
                DataList.extend([
                    DataCervicalA,
                    DataCervicalB,
                    DataCervicalC,
                    DataCervicalD,
                ])
            elif getattr(args, 'public_dataset', 'polyp') == 'prostate':
                DataList.extend([
                    DataProstateBIDMC,
                    DataProstateBMC,
                    DataProstateHK,
                    DataProstateI2CVB,
                    DataProstateRUNMC,
                    DataProstateUCL,
                ])
            elif getattr(args, 'public_dataset', 'polyp') == 'isic':
                DataList.extend([
                    DataISICA,
                    DataISICB,
                    DataISICC,
                    DataISICD,
                ])
            else:
                if args.cvc:
                    DataList.append(DataCVC)
                if args.kva:
                    DataList.append(DataKVA)

        # Fairness mode
        if args.fairness_mode:
            if args.use_weight:
                    if args.use_public_dataset:
                        if args.fairness_baseline == 'rex':
                            self.alg = FedAvgOOD_Weighted_Public_REx(DataList, FedAvgModel, args)
                            return
                    elif args.use_private_dataset:
                        if args.fairness_baseline == 'rex':
                            self.alg = FedAvgOOD_Weighted_Private_REx(DataList, FedAvgModel, args)
                            return

        # alg
        elif args.alg == 'fedavg':
            if args.use_public_dataset:
                self.alg = FedAvgTrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'performance_fair':
            if args.use_public_dataset:
                self.alg = PerformanceFairTrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'csage':
            if args.use_public_dataset:
                self.alg = CSAGETrainPublic(DataList, FedAvgModel, args)
                return
            elif args.use_private_dataset:
                self.alg = FedAvgTrainPrivate(DataList, FedAvgModel, args)
                return
        elif args.alg == 'fedlwr':
            if args.use_public_dataset:
                self.alg = FedLWRTrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfair':
            if args.use_public_dataset:
                self.alg = SPUFlexFairTrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv1':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV1TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv2':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV2TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv21':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV21TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv22':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV22TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv23':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV23TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv24':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV24TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv3':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV3TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv4':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV4TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv5':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV5TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'spuflexfairv6':
            if args.use_public_dataset:
                self.alg = SPUFlexFairV6TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'ev1':
            if args.use_public_dataset:
                self.alg = EV1TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'ev11':
            if args.use_public_dataset:
                self.alg = EV11TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'ev12':
            if args.use_public_dataset:
                self.alg = EV12TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv1':
            if args.use_public_dataset:
                self.alg = QV1TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv2':
            if args.use_public_dataset:
                self.alg = QV2TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv2s':
            if args.use_public_dataset:
                self.alg = QV2STrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv2r':
            if args.use_public_dataset:
                self.alg = QV2RTrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv2r2':
            if args.use_public_dataset:
                self.alg = QV2R2TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv3':
            if args.use_public_dataset:
                self.alg = QV3TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv4':
            if args.use_public_dataset:
                self.alg = QV4TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'qv41':
            if args.use_public_dataset:
                self.alg = QV41TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'av1':
            if args.use_public_dataset:
                self.alg = AV1TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'ev2':
            if args.use_public_dataset:
                self.alg = EV2TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'ev3':
            if args.use_public_dataset:
                self.alg = EV3TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'ev21':
            if args.use_public_dataset:
                self.alg = EV21TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'nv':
            if args.use_public_dataset:
                self.alg = NVTrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'nv2':
            if args.use_public_dataset:
                self.alg = NV2TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'nv3':
            if args.use_public_dataset:
                self.alg = NV3TrainPublic(DataList, FedAvgModel, args)
                return
        elif args.alg == 'fedprox':
            if args.use_public_dataset:
                self.alg = FedProxTrainPublic(DataList, FedProxModel, args)
                return
            elif args.use_private_dataset:
                self.alg = FedProxTrainPrivate(DataList, FedProxModel, args)
                return
        elif args.alg == 'scaffold':
            if args.use_public_dataset:
                self.alg = ScaffoldTrainPublic(DataList, ScaffoldModel, args)
                return
            elif args.use_private_dataset:
                self.alg = ScaffoldTrainPrivate(DataList, ScaffoldModel, args)
                return
        elif args.alg == 'fednova':
            if args.use_public_dataset:
                self.alg = FedNovaTrainPublic(DataList, FedNovaModel, args)
                return
            elif args.use_private_dataset:
                self.alg = FedNovaTrainPrivate(DataList, FedNovaModel, args)
                return
        elif args.alg == 'fairmixup':
            if args.use_public_dataset:
                self.alg = FairMixupTrainPublic(DataList, FairMixupModel, args)
                return
            elif args.use_private_dataset:
                self.alg = FairMixupTrainPrivate(DataList, FairMixupModel, args)
                return
        elif args.alg == 'fairfed':
            if args.use_public_dataset:
                self.alg = FairFedTrainPublic(DataList, FairMixupModel, args)
                return
            elif args.use_private_dataset:
                self.alg = FairFedTrainPrivate(DataList, FairMixupModel, args)
                return            
        else:
            self.alg = None

    def train(self):
        self.alg.train()


