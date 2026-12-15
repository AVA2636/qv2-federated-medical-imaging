import os

from FedMethods.FedRequirements import *
from FedBasicFunc.Models.FedAvgModel import FedAvgModel


class FedAvgTrainPublic(object):
    def __init__(self, DataList, FedAvgModel, args):
        ## dataset
        self.args = args
        self.DataList = DataList

        self.ret_0_list = []
        self.ret_1_list = []

        self.loader_list = []
        self.max_dice_test = list(0 for i in range(args.site_num))
        self.max_iou_test = list(0 for i in range(args.site_num))
        self.max_dice_val = list(0 for i in range(args.site_num))
        self.latest_client_losses = [1.0 for _ in range(args.site_num)]
        self.max_iou_val = list(0 for i in range(args.site_num))
        for site in range(args.site_num):
            dataset = DataList[site](args)
            if self._uses_matched_local_budget():
                batch_size = max(
                    1, round(len(dataset) * 1.0 / args.fairness_step)
                )
            else:
                batch_size = args.batch_size
            self.loader_list.append(DataLoader(dataset, batch_size=batch_size,
                                               pin_memory=True, shuffle=True,
                                               num_workers=args.num_workers))

        ## GLOBAL model
        self.global_model = FedAvgModel(args)
        self.global_model.train(True)
        self.global_model.cuda()

        ## SUB model
        self.sub_model_list = []
        for site in range(args.site_num):
            self.sub_model_list.append(FedAvgModel(args))
            self.sub_model_list[site].train(True)
            self.sub_model_list[site].cuda()

        now = datetime.datetime.now()
        self.local_time = now.strftime("%Y-%m-%d %H_%M_%S")

        ## parameter
        self.optimizer_list = []
        self.logger_list = []
        for model_index in range(args.site_num):
            base, head = [], []
            for name, param in self.sub_model_list[model_index].named_parameters():
                if 'bkbone' in name:
                    base.append(param)
                else:
                    head.append(param)
            self.optimizer_list.append(torch.optim.SGD([{'params': base, 'lr': 0.1 * args.lr},
                                                        {'params': head, 'lr': args.lr}],
                                                       momentum=args.momentum, weight_decay=args.weight_decay,
                                                       nesterov=args.nesterov))
            self.logger_list.append(
                SummaryWriter(args.savepath + self.local_time + '/log/Client' + str(model_index + 1)))

    def train(self):
        global_step_list = list(0 for i in range(self.args.site_num))

        # Fed counter
        com_counter = 0

        # get dataset size
        dataset_size = []
        dataset_total_size = 0
        for loader in self.loader_list:
            dataset_size.append(len(loader.dataset))
            dataset_total_size += len(loader.dataset)

        for epoch in range(self.args.epoch):
            if epoch + 1 in [64, 96]:
                self.optimizer_list[loader_model_index].param_groups[0]['lr'] *= 0.5
                self.optimizer_list[loader_model_index].param_groups[1]['lr'] *= 0.5

            # Fed
            global_para = self.global_model.state_dict()
            # Init
            if com_counter == 0:
                if self.args.is_same_initial:
                    # replace client with global(for init)
                    for model_index in range(self.args.site_num):
                        self.sub_model_list[model_index].load_state_dict(global_para)
            # for every epoch, every sub model run once
            elif com_counter % self.args.com_round == 0:
                # calculate communicate cost
                sub_net_size = 0
                for model_index in range(self.args.site_num):
                    sub_net_size += sys.getsizeof(self.sub_model_list[model_index].state_dict())
                print("*** FedAvg Execute ***")
                aggregation_start_time = time.process_time()
                global_para = self._aggregate_global(global_para, dataset_size, dataset_total_size)
                # update global
                self.global_model.load_state_dict(global_para)
                
                cur_model_path = self.args.savepath + self.local_time + '/model/'
                if not os.path.exists(cur_model_path):
                    os.makedirs(cur_model_path)
                if self.args.save_global_checkpoints:
                    torch.save(self.global_model.state_dict(),
                               cur_model_path + 'model_global-epoch=' + str(com_counter))
                
                # update client
                if hasattr(self, '_sync_global_to_clients'):
                    self._sync_global_to_clients(global_para)
                else:
                    for model_index in range(self.args.site_num):
                        self.sub_model_list[model_index].load_state_dict(global_para)

                aggregation_end_time = time.process_time()

                # calculate communicate cost
                global_net_size = self.args.site_num * sys.getsizeof(self.global_model.state_dict())
                for loader_index in range(self.args.site_num):
                    self.logger_list[loader_index].add_scalar('time/aggregation_time)',
                                                              aggregation_end_time - aggregation_start_time,
                                                              epoch)
                    self.logger_list[loader_index].add_scalar('communication/sub_model_total_size)',
                                                              sub_net_size,
                                                              epoch)
                    self.logger_list[loader_index].add_scalar('communication/global_model_total_size)',
                                                              global_net_size,
                                                              epoch)
                # cur_model_path = self.args.savepath  + self.local_time + '/model/'
                # if not os.path.exists(cur_model_path):
                #     os.makedirs(cur_model_path)
                ret_0, ret_1 = RunFedTestKVA_CVC(self.global_model,
                                                 self.args, cur_model_path, com_counter - 1)
                f = open(cur_model_path + "global.csv", 'a+')
                writer = csv.writer(f)
                writer.writerow([str(value) for value in ret_0])
                f.close()
                print("*** FedAvg Complete ***")

            matched_local_steps = (
                max(len(loader) for loader in self.loader_list)
                if self._uses_matched_local_budget()
                else None
            )
            for loader_model_index in range(self.args.site_num):
                epoch_start_time = time.process_time()

                loss_ce = 0
                loss_dice = 0
                loss_sum = 0.0
                loss_sq_sum = 0.0
                loss_count = 0
                score_sum = 0.0
                score_sq_sum = 0.0
                loader = self.loader_list[loader_model_index]
                if matched_local_steps is None:
                    batch_iterator = enumerate(loader)
                else:
                    batch_iterator = self._repeat_batches(
                        loader, matched_local_steps
                    )
                for batch_index, (image, mask) in batch_iterator:
                    single_image_start_time = time.process_time()
                    image, mask = image.cuda().float(), mask.cuda().float()
                    rand = int(np.random.choice([256, 288, 320, 352], p=[0.1, 0.2, 0.3, 0.4]))
                    image = F.interpolate(image, size=(rand, rand), mode='bilinear')
                    mask = F.interpolate(mask.unsqueeze(1), size=(rand, rand), mode='nearest').squeeze(1)

                    pred = self.sub_model_list[loader_model_index](image)
                    pred = F.interpolate(pred, size=mask.shape[1:], mode='bilinear', align_corners=True)[:, 0, :, :]
                    loss_ce, loss_dice = bce_dice(pred, mask)

                    self.optimizer_list[loader_model_index].zero_grad()
                    scale_loss = loss_ce + loss_dice
                    if not torch.isfinite(scale_loss):
                        print('[Client 0%d] skip non-finite loss at epoch %d batch %d' % (
                            loader_model_index + 1, epoch + 1, batch_index + 1))
                        continue
                    scale_loss.backward()
                    if hasattr(self, '_prepare_optimizer_step'):
                        if not self._prepare_optimizer_step(loader_model_index):
                            self.optimizer_list[loader_model_index].zero_grad()
                            print('[Client 0%d] skip non-finite gradients at epoch %d batch %d' % (
                                loader_model_index + 1, epoch + 1, batch_index + 1))
                            continue
                    self.optimizer_list[loader_model_index].step()
                    loss_value = float(scale_loss.detach().cpu())
                    score_value = max(0.0, min(1.0, 1.0 - float(loss_dice.detach().cpu())))
                    loss_sum += loss_value
                    loss_sq_sum += loss_value * loss_value
                    loss_count += 1
                    score_sum += score_value
                    score_sq_sum += score_value * score_value
                    single_image_end_time = time.process_time()

                    ## log
                    global_step_list[loader_model_index] += 1
                    self.logger_list[loader_model_index].add_scalar('lr/lr',
                                                                    self.optimizer_list[
                                                                        loader_model_index].param_groups[0]['lr'],
                                                                    global_step=global_step_list[loader_model_index])
                    self.logger_list[loader_model_index].add_scalar('loss/loss_ce',
                                                                    loss_ce,
                                                                    global_step=global_step_list[loader_model_index])
                    self.logger_list[loader_model_index].add_scalar('loss/loss_dice',
                                                                    loss_dice,
                                                                    global_step=global_step_list[loader_model_index])
                    self.logger_list[loader_model_index].add_scalar('loss/loss_total',
                                                                    scale_loss,
                                                                    global_step=global_step_list[loader_model_index])
                    self.logger_list[loader_model_index].add_scalar('time/single_image_process',
                                                                    single_image_end_time - single_image_start_time,
                                                                    global_step=global_step_list[loader_model_index])
                    if self.args.max_steps_per_epoch > 0 and batch_index + 1 >= self.args.max_steps_per_epoch:
                        break

                print('[Client 0%d, Epoch %d/%d]%s | lr=%.6f | ce=%.6f | dice=%.6f' % (
                    loader_model_index + 1, epoch + 1, self.args.epoch, datetime.datetime.now(),
                    self.optimizer_list[loader_model_index].param_groups[0]['lr'], loss_ce.item(), loss_dice.item()))
                mean_loss = loss_sum / max(loss_count, 1)
                variance = max(loss_sq_sum / max(loss_count, 1) - mean_loss * mean_loss, 0.0)
                self.latest_client_losses[loader_model_index] = mean_loss
                if hasattr(self, 'latest_client_loss_variances'):
                    self.latest_client_loss_variances[loader_model_index] = variance
                if hasattr(self, 'latest_client_scores'):
                    mean_score = score_sum / max(loss_count, 1)
                    score_variance = max(
                        score_sq_sum / max(loss_count, 1) - mean_score * mean_score, 0.0
                    )
                    self.latest_client_scores[loader_model_index] = mean_score
                    self.latest_client_score_variances[loader_model_index] = score_variance

                if epoch + 1 > self.args.start_test_epoch:
                    cur_model_path = self.args.savepath  + self.local_time + '/model/Client' + str(
                        loader_model_index + 1) + '/'
                    if not os.path.exists(cur_model_path):
                        os.makedirs(cur_model_path)
                    ret_0, ret_1 = RunFedTestKVA_CVC(self.sub_model_list[loader_model_index],
                                                     self.args, cur_model_path, epoch)
                    mean_dice_test = ret_0[0]

                    self.logger_list[loader_model_index].add_scalar('test/mean dice', mean_dice_test, epoch + 1)
                    self.logger_list[loader_model_index].add_scalar('test/CVC dice', ret_0[1], epoch + 1)
                    self.logger_list[loader_model_index].add_scalar('test/KVA dice', ret_0[2], epoch + 1)
                    self.logger_list[loader_model_index].add_scalar('test/A=0 dice', ret_0[3], epoch + 1)
                    self.logger_list[loader_model_index].add_scalar('test/A=1 dice', ret_0[4], epoch + 1)

                    self.ret_0_list.append(ret_0)
                    self.ret_1_list.append(ret_1)

                    if mean_dice_test > self.max_dice_test[loader_model_index]:
                        self.max_dice_test[loader_model_index] = mean_dice_test

                if epoch + 1 > self.args.start_save_model and (epoch + 1) % self.args.save_model_per_epoch == 0:
                    cur_path = self.args.savepath + self.local_time + '/model/Client' + str(
                        loader_model_index + 1) + '/'
                    if not os.path.exists(cur_path):
                        os.makedirs(cur_path)
                    # torch.save(self.sub_model_list[loader_model_index].state_dict(),
                    #            self.args.savepath + '/FedAvg/' + self.local_time + '/model/Client' + str(
                    #                loader_model_index + 1) + '/model-epoch=' + str(epoch + 1))

                epoch_end_time = time.process_time()
                self.logger_list[loader_model_index].add_scalar('time/epoch_process',
                                                                epoch_end_time - epoch_start_time,
                                                                epoch + 1)

            
            com_counter += 1

        # Matched formal baselines must include the final local epoch before
        # evaluating the global model.
        if self._requires_final_sync():
            print("*** Final FedAvg Execute ***")
            global_para = self._aggregate_global(
                self.global_model.state_dict(), dataset_size, dataset_total_size
            )
            self.global_model.load_state_dict(global_para)
            cur_model_path = self.args.savepath + self.local_time + '/model/'
            if not os.path.exists(cur_model_path):
                os.makedirs(cur_model_path)
            if (self.args.save_global_checkpoints
                    or self.args.save_final_global_checkpoint):
                torch.save(
                    self.global_model.state_dict(),
                    cur_model_path + 'model_global-epoch=' + str(self.args.epoch),
                )
            ret_0, _ = RunFedTestKVA_CVC(
                self.global_model, self.args, cur_model_path, self.args.epoch - 1
            )
            with open(cur_model_path + "global.csv", 'a+', newline='') as output:
                csv.writer(output).writerow([str(value) for value in ret_0])
            print("*** Final FedAvg Complete ***")

        log_file = open(self.args.savepath  + self.local_time + '/args.txt', "w")
        for arg in vars(self.args):
            log_file.write(str(arg) + ':' + str(getattr(self.args, arg)) + '\n')
        for site in range(self.args.site_num):
            print("[FedAvg] SITE[" + str(site) + "]\tDICE: " + str(self.max_dice_test[site]))
            log_file.write("[FedAvg] SITE[" + str(site) + "]\tDICE: " + str(self.max_dice_test[site]))
        for ret_index in range(len(self.ret_0_list)):
            log_file.write("[ret_0]Epoch:" + str(ret_index + 1) + "\t" + str(self.ret_0_list[ret_index]) + "\n")
            log_file.write("[ret_1]Epoch:" + str(ret_index + 1) + "\t" + str(self.ret_1_list[ret_index]) + "\n")
        log_file.close()

    def _uses_matched_local_budget(self):
        return bool(
            self.args.fedavg_match_spuv2_budget
            and (
                getattr(self.args, 'method', None) == 'fedavg'
                or getattr(self.args, 'alg', None) == 'performance_fair'
            )
        )

    def _requires_final_sync(self):
        return (
            getattr(self.args, 'method', None) == 'fedavg'
            or getattr(self.args, 'alg', None) == 'performance_fair'
        )

    @staticmethod
    def _repeat_batches(loader, steps):
        iterator = iter(loader)
        for batch_index in range(steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            yield batch_index, batch

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        """Aggregate client state dictionaries; subclasses can customize this hook."""
        aggregation_weights = (
            self._aggregation_weights(dataset_size)
            if hasattr(self, '_aggregation_weights')
            else [size / dataset_total_size for size in dataset_size]
        )
        aggregated = {}
        for model_index, model in enumerate(self.sub_model_list):
            for key, value in model.state_dict().items():
                contribution = value * aggregation_weights[model_index]
                aggregated[key] = contribution if model_index == 0 else aggregated[key] + contribution
        return aggregated
