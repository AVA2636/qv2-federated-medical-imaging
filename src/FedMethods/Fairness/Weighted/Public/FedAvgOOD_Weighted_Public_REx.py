import os

import torch

from FedMethods.FedRequirements import *


def get_bce_dice_per_sample(predictions, masks):
    loss_ce, loss_dice = [], []
    for pred, mk in zip(predictions, masks):
        l_ce, l_dice = bce_dice(pred.unsqueeze(0), mk.unsqueeze(0))
        loss_ce.append(l_ce)
        loss_dice.append(l_dice)
    return loss_ce, loss_dice


def get_mean_losses(model, images, masks):
    predictions = model(images)
    predictions = F.interpolate(
        predictions, size=masks.shape[1:], mode='bilinear', align_corners=True
    )[:, 0, :, :]
    loss_ce, loss_dice = get_bce_dice_per_sample(predictions, masks)
    return torch.stack(loss_ce).mean(), torch.stack(loss_dice).mean()


def set_batchnorm_tracking(model, enabled):
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.track_running_stats = enabled


class FedAvgOOD_Weighted_Public_REx(object):
    def __init__(self, DataList, FedAvgModel, args):
        ## dataset
        self.args = args
        self.DataList = list(DataList)
        self.args.site_num = len(self.DataList)

        self.ret_0_list = []
        self.ret_1_list = []

        self.loader_list = []
        self.max_dice_test = list(0 for i in range(len(self.DataList)))
        for site in range(len(self.DataList)):
            dataset = self.DataList[site](args)
            batch_size = max(1, round(len(dataset) * 1.0 / args.fairness_step))
            self.loader_list.append(DataLoader(dataset, batch_size=batch_size,
                                               pin_memory=True, shuffle=True,
                                               num_workers=args.num_workers))
        self.set_batch_size = [loader.batch_size for loader in self.loader_list]
        self.total_batch_size = sum(self.set_batch_size)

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
        self.local_time = now.strftime("%m%d %H%M%S")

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
        global_step = 0
        if hasattr(torch.amp, 'GradScaler'):
            scaler = torch.amp.GradScaler('cuda', enabled=bool(self.args.fairness_amp))
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=bool(self.args.fairness_amp))

        # Fed counter
        com_counter = 0

        # get dataset size
        dataset_size = []
        dataset_total_size = 0
        for loader in self.loader_list:
            dataset_size.append(len(loader.dataset))
            dataset_total_size += len(loader.dataset)

        for epoch in range(self.args.epoch):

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
                global_para = self._sync_global_models(
                    dataset_size, dataset_total_size, com_counter
                )

                aggregation_end_time = time.process_time()

                evaluation_epoch = (
                    com_counter - 1
                    if hasattr(self, '_after_global_sync')
                    else epoch
                )
                self._evaluate_global_model(evaluation_epoch)
                print("*** FedAvg Complete ***")

            dataloader_iterator_list = []
            StopIteration_mark = []
            for loader_index in range(len(self.loader_list)):
                dataloader_iterator_list.append(iter(self.loader_list[loader_index]))
                StopIteration_mark.append(False)


            epoch_step = 0
            while True:
                image_list = []
                mask_list = []
                # dataset prepare
                ################################# loader #################################
                for loader_index in range(len(self.loader_list)):
                    try:
                        image_, mask_ = next(dataloader_iterator_list[loader_index])
                    except StopIteration:
                        dataloader_iterator_list[loader_index] = iter(self.loader_list[loader_index])
                        image_, mask_ = next(dataloader_iterator_list[loader_index])
                        StopIteration_mark[loader_index] = True

                    # all iter complete
                    if all(element == True for element in StopIteration_mark):
                        break

                    image_, mask_ = image_.cuda().float(), mask_.cuda().float()
                    rand = int(np.random.choice([256, 288, 320, 352], p=[0.1, 0.2, 0.3, 0.4]))
                    # rand = 256
                    image_ = F.interpolate(image_, size=(rand, rand), mode='bilinear')
                    mask_ = F.interpolate(mask_.unsqueeze(1), size=(rand, rand), mode='nearest').squeeze(1)
                    image_list.append(image_)
                    mask_list.append(mask_)

                # test again
                if all(element == True for element in StopIteration_mark):
                    break

                if self.args.sequential_fairness_backward:
                    # The original code retains both sites' full-batch graphs at once.
                    # First obtain the scalar fairness coefficients without graphs,
                    # then backpropagate each site's mathematically equivalent term.
                    for model in self.sub_model_list:
                        set_batchnorm_tracking(model, False)
                    with torch.no_grad():
                        with torch.autocast(
                                device_type='cuda', dtype=torch.float16,
                                enabled=bool(self.args.fairness_amp)):
                            probe_pairs = [
                                get_mean_losses(model, images, masks)
                                for model, images, masks in zip(
                                    self.sub_model_list, image_list, mask_list
                                )
                            ]
                    for model in self.sub_model_list:
                        set_batchnorm_tracking(model, True)

                    probe_losses = torch.stack([
                        self._fairness_risk(loss_ce, loss_dice)
                        for loss_ce, loss_dice in probe_pairs
                    ]).detach().requires_grad_(True)
                    sample_counts = probe_losses.new_tensor([
                        len(images) for images in image_list
                    ])
                    probe_mean = (probe_losses * sample_counts).sum() / sample_counts.sum()
                    full_batch = all(
                        len(images) == expected
                        for images, expected in zip(image_list, self.set_batch_size)
                    )
                    penalty, penalty_grad = self._fairness_penalty_gradient(
                        probe_losses, sample_counts, full_batch, epoch
                    )
                    if hasattr(self, '_weighted_fairness_gradient'):
                        weighted_penalty_grad = self._weighted_fairness_gradient(
                            penalty_grad, epoch
                        )
                    else:
                        weighted_penalty_grad = (
                            self._fairness_weight(epoch) * penalty_grad
                        )

                    for optimizer in self.optimizer_list:
                        optimizer.zero_grad()
                    logged_losses = []
                    custom_optimizer_step = hasattr(self, '_fairness_optimizer_step')
                    for site_index, (images, masks) in enumerate(zip(image_list, mask_list)):
                        with torch.autocast(
                                device_type='cuda', dtype=torch.float16,
                                enabled=bool(self.args.fairness_amp)):
                            loss_ce, loss_dice = get_mean_losses(
                                self.sub_model_list[site_index], images, masks
                            )
                            task_loss = loss_ce + loss_dice
                            fairness_risk = self._fairness_risk(loss_ce, loss_dice)
                            fairness_loss = (
                                weighted_penalty_grad[site_index] * fairness_risk
                            )
                            safety_loss = None
                            if hasattr(self, '_safety_gradient_coefficient'):
                                safety_loss = (
                                    self._safety_gradient_coefficient(site_index)
                                    * fairness_risk
                                )
                            site_loss = task_loss + fairness_loss
                        if custom_optimizer_step:
                            self._fairness_optimizer_step(
                                site_index, task_loss, fairness_loss, epoch,
                                safety_loss=safety_loss,
                            )
                        else:
                            scaler.scale(site_loss).backward()
                        logged_losses.append((loss_ce.detach(), loss_dice.detach()))

                    for site_index in range(self.args.site_num):
                        self.logger_list[site_index].add_scalar(
                            'ood/ce_loss', logged_losses[site_index][0], global_step)
                        self.logger_list[site_index].add_scalar(
                            'ood/dice_loss', logged_losses[site_index][1], global_step)
                        self.logger_list[site_index].add_scalar(
                            'ood/penalty', penalty.detach(), global_step)
                        if not custom_optimizer_step:
                            scaler.step(self.optimizer_list[site_index])
                    if not custom_optimizer_step:
                        scaler.update()

                    global_step += 1
                    epoch_step += 1
                    if self.args.max_steps_per_epoch > 0 and epoch_step >= self.args.max_steps_per_epoch:
                        break
                    continue

                site_ce_losses, site_dice_losses = [], []
                all_per_sample_ce = []
                for model, images, masks in zip(
                        self.sub_model_list, image_list, mask_list):
                    predictions = model(images)
                    predictions = F.interpolate(
                        predictions, size=masks.shape[1:], mode='bilinear',
                        align_corners=True
                    )[:, 0, :, :]
                    per_sample_ce, per_sample_dice = get_bce_dice_per_sample(
                        predictions, masks
                    )
                    all_per_sample_ce.extend(per_sample_ce)
                    site_ce_losses.append(torch.stack(per_sample_ce).mean())
                    site_dice_losses.append(torch.stack(per_sample_dice).mean())

                mean = torch.stack(all_per_sample_ce).mean()
                
                weight_list = []
                for weight_index in range(len(self.set_batch_size)):
                    weight_list.append(self.set_batch_size[weight_index] * 1.0 / self.total_batch_size)
                # losses = torch.stack([loss_ce_1 * weight_list[0], loss_ce_2 * weight_list[1]], dim=0)
                losses = torch.stack(site_ce_losses, dim=0)
                # mean_orig = torch.mean(losses)
                
                print(StopIteration_mark)
                if all(
                        len(images) == expected
                        for images, expected in zip(image_list, self.set_batch_size)):
                    penalty = ((losses - mean) ** 2).mean()
                else:
                    penalty = torch.zeros((), device=losses.device)
                # total_loss = (loss_ce_1 + loss_dice_1) * weight_list[0] \
                #              + (loss_ce_2 + loss_dice_2) * weight_list[1] \
                #              + penalty * self.args.penalty_weight
                total_loss = sum(
                    ce + dice for ce, dice in zip(site_ce_losses, site_dice_losses)
                ) + penalty * self.args.penalty_weight

                for site_index in range(self.args.site_num):
                    self.logger_list[site_index].add_scalar(
                        'ood/ce_loss', site_ce_losses[site_index], global_step)
                    self.logger_list[site_index].add_scalar(
                        'ood/dice_loss', site_dice_losses[site_index], global_step)
                    self.logger_list[site_index].add_scalar(
                        'ood/penalty', penalty, global_step)
                    self.optimizer_list[site_index].zero_grad()
                total_loss.backward()
                for optimizer in self.optimizer_list:
                    optimizer.step()
                global_step += 1
                epoch_step += 1
                if self.args.max_steps_per_epoch > 0 and epoch_step >= self.args.max_steps_per_epoch:
                    break

            print('[Epoch %d/%d]%s' % (
                epoch + 1, self.args.epoch, datetime.datetime.now()))
            for loader_model_index in range(self.args.site_num):
                if epoch + 1 > self.args.start_test_epoch:
                    cur_model_path = self.args.savepath + self.local_time + '/model/Client' + str(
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
                    #            self.args.savepath + '/FedAvg_OOD/' + self.local_time + '/model/Client' + str(
                    #                loader_model_index + 1) + '/model-epoch=' + str(epoch + 1))

            
            com_counter += 1

        # Compare all formal methods after the same number of local updates.
        # V2 also audits this final synchronization; plain FlexFair only needs
        # the normal aggregation and shared test evaluation.
        if self._requires_final_sync():
            print("*** Final FedAvg Execute ***")
            self._sync_global_models(
                dataset_size, dataset_total_size, com_counter
            )
            self._evaluate_global_model(self.args.epoch - 1)
            print("*** Final FedAvg Complete ***")

        log_file = open(self.args.savepath + self.local_time + '/args.txt', "w")
        for arg in vars(self.args):
            log_file.write(str(arg) + ':' + str(getattr(self.args, arg)) + '\n')
        for site in range(self.args.site_num):
            print("[FedAvg+OOD] SITE[" + str(site) + "]\tDICE: " + str(self.max_dice_test[site]))
            log_file.write("[FedAvg+OOD] SITE[" + str(site) + "]\tDICE: " + str(self.max_dice_test[site]))
            for ret_index in range(len(self.ret_0_list)):
                log_file.write("[ret_0]Epoch:" + str(ret_index +1) + "\t" + str(self.ret_0_list[ret_index]))
                log_file.write("[ret_1]Epoch:" + str(ret_index + 1) + "\t" + str(self.ret_1_list[ret_index]))
        log_file.close()

    def _requires_final_sync(self):
        return (
            hasattr(self, '_after_global_sync')
            or getattr(self.args, 'method', None) == 'flexfair'
        )

    def _sync_global_models(self, dataset_size, dataset_total_size, audit_round):
        global_para = self._aggregate_global(
            self.global_model.state_dict(), dataset_size, dataset_total_size
        )
        self.global_model.load_state_dict(global_para)
        for model in self.sub_model_list:
            model.load_state_dict(global_para)
        if hasattr(self, '_after_global_sync'):
            self._after_global_sync(audit_round)
        return global_para

    def _evaluate_global_model(self, epoch):
        cur_model_path = self.args.savepath + self.local_time + '/model/'
        if not os.path.exists(cur_model_path):
            os.makedirs(cur_model_path)
        ret_0, _ = RunFedTestKVA_CVC(
            self.global_model, self.args, cur_model_path, epoch
        )
        with open(cur_model_path + "global.csv", 'a+', newline='') as output:
            writer = csv.writer(output)
            writer.writerow([str(value) for value in ret_0])

    def _fairness_weight(self, epoch):
        return float(self.args.penalty_weight)

    def _fairness_risk(self, loss_ce, loss_dice):
        return loss_ce

    def _fairness_penalty_gradient(self, probe_losses, sample_counts, full_batch, epoch):
        if not full_batch:
            return probe_losses.new_zeros(()), torch.zeros_like(probe_losses)
        probe_mean = (probe_losses * sample_counts).sum() / sample_counts.sum()
        penalty = ((probe_losses - probe_mean) ** 2).mean()
        penalty_grad = torch.autograd.grad(penalty, probe_losses)[0].detach()
        return penalty.detach(), penalty_grad

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        weights = [size / dataset_total_size for size in dataset_size]
        aggregated = {}
        for model_index, model in enumerate(self.sub_model_list):
            for key, value in model.state_dict().items():
                contribution = value * weights[model_index]
                aggregated[key] = contribution if model_index == 0 else aggregated[key] + contribution
        return aggregated
