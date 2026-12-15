"""Task-adapted performance-fair baselines from the Huang et al. survey.

The shared optimizer, model, and evaluation protocol are held fixed so the
experiment isolates aggregation behavior. These are transparent task adapters,
not claims of bit-for-bit reproduction of each source repository.
"""

import math

from FedMethods.Normal.Public.FedAvg import FedAvgTrainPublic


METHOD_DESCRIPTIONS = {
    'afl': 'AFL adapter: exponentiated-gradient worst-client mixture',
    'qffl': 'q-FFL adapter: loss-powered client reweighting',
    'fedmgda': 'FedMGDA+ adapter: minimum-norm multi-objective direction',
    'fcfl': 'FCFL adapter: smooth maximum-loss aggregation',
    'fedheal': 'FedHEAL adapter: conflict-aware update equalization',
    'fedce': 'FedCE adapter: data, difficulty, and update-contribution weighting',
}


class PerformanceFairTrainPublic(FedAvgTrainPublic):
    def __init__(self, DataList, FedAvgModel, args):
        self.performance_fair_method = args.method
        self.afl_eta = float(getattr(args, 'afl_eta', 2.0))
        self.qffl_q = float(getattr(args, 'qffl_q', 2.0))
        self.fedmgda_min_weight = float(
            getattr(args, 'fedmgda_min_weight', 0.1)
        )
        self.fcfl_beta = float(getattr(args, 'fcfl_beta', 3.0))
        self.fedheal_alignment_floor = float(
            getattr(args, 'fedheal_alignment_floor', 0.05)
        )
        self.fedce_offset = float(getattr(args, 'fedce_offset', 0.5))
        self.latest_client_losses = [1.0 for _ in range(args.site_num)]
        super().__init__(DataList, FedAvgModel, args)
        self.args.performance_fair_variant = 'task_adapted_huang2024'
        total = sum(len(loader.dataset) for loader in self.loader_list)
        self._afl_mixture = [len(loader.dataset) / total for loader in self.loader_list]

    @staticmethod
    def _normalize(raw):
        raw = [max(float(value), 1e-12) for value in raw]
        total = sum(raw)
        return [value / total for value in raw]

    def _client_update_geometry(self):
        global_state = self.global_model.state_dict()
        client_states = [model.state_dict() for model in self.sub_model_list]
        norms = [0.0 for _ in client_states]
        dots = [[0.0 for _ in client_states] for _ in client_states]
        for key, global_value in global_state.items():
            if not global_value.is_floating_point():
                continue
            updates = [
                (global_value.detach() - state[key].detach()).double().reshape(-1)
                for state in client_states
            ]
            for i, update_i in enumerate(updates):
                norms[i] += float(update_i.dot(update_i))
                for j in range(i, len(updates)):
                    value = float(update_i.dot(updates[j]))
                    dots[i][j] += value
                    if i != j:
                        dots[j][i] += value
        return norms, dots

    def _fedmgda_weights(self):
        norms, dots = self._client_update_geometry()
        client_count = len(norms)
        floor = self.fedmgda_min_weight
        free_mass = 1.0 - client_count * floor
        if free_mass < -1e-12:
            raise ValueError('FedMGDA+ minimum weight is infeasible')
        if free_mass <= 1e-12:
            return [1.0 / client_count] * client_count

        # Frank-Wolfe solves min_w w^T G w on the bounded simplex, where G
        # is the Gram matrix of client update directions. This supports any
        # number of clients and reduces to the usual two-client solution.
        weights = [1.0 / client_count] * client_count
        for _ in range(100):
            gradient = [
                2.0 * sum(dots[i][j] * weights[j]
                          for j in range(client_count))
                for i in range(client_count)
            ]
            vertex_index = min(range(client_count), key=gradient.__getitem__)
            vertex = [floor] * client_count
            vertex[vertex_index] += free_mass
            direction = [target - current
                         for target, current in zip(vertex, weights)]
            denominator = sum(
                direction[i] * dots[i][j] * direction[j]
                for i in range(client_count)
                for j in range(client_count)
            )
            if denominator <= 1e-18:
                break
            numerator = -sum(
                weights[i] * dots[i][j] * direction[j]
                for i in range(client_count)
                for j in range(client_count)
            )
            step = min(1.0, max(0.0, numerator / denominator))
            if step <= 1e-10:
                break
            weights = [current + step * delta
                       for current, delta in zip(weights, direction)]
        return self._normalize(weights)

    def _fedheal_weights(self):
        norms, dots = self._client_update_geometry()
        raw = []
        for index, norm in enumerate(norms):
            alignment = sum(dots[index]) / max(
                math.sqrt(max(norm, 1e-12) * max(sum(norms), 1e-12)), 1e-12
            )
            raw.append(
                max(alignment, self.fedheal_alignment_floor)
                / math.sqrt(max(norm, 1e-12))
            )
        return self._normalize(raw)

    def _fedce_weights(self, dataset_size, losses):
        norms, dots = self._client_update_geometry()
        mean_loss = sum(losses) / len(losses)
        raw = []
        for index, (size, loss) in enumerate(zip(dataset_size, losses)):
            alignment = sum(dots[index]) / max(
                math.sqrt(max(norms[index], 1e-12) * max(sum(norms), 1e-12)),
                1e-12,
            )
            difficulty = self.fedce_offset + loss / max(mean_loss, 1e-12)
            contribution = self.fedce_offset + max(alignment, 0.0)
            raw.append(size * difficulty * contribution)
        return self._normalize(raw)

    def _performance_fair_weights(self, dataset_size):
        losses = [max(float(v), 1e-6) for v in self.latest_client_losses]
        method = self.performance_fair_method
        if method == 'afl':
            shifted = [value - max(losses) for value in losses]
            self._afl_mixture = self._normalize([
                weight * math.exp(self.afl_eta * loss)
                for weight, loss in zip(self._afl_mixture, shifted)
            ])
            return self._afl_mixture
        elif method == 'qffl':
            raw = [value ** self.qffl_q for value in losses]
        elif method == 'fedmgda':
            return self._fedmgda_weights()
        elif method == 'fcfl':
            raw = [
                math.exp(self.fcfl_beta * (value - max(losses)))
                for value in losses
            ]
        elif method == 'fedheal':
            return self._fedheal_weights()
        elif method == 'fedce':
            return self._fedce_weights(dataset_size, losses)
        else:
            raw = list(dataset_size)
        return self._normalize(raw)

    def _aggregation_weights(self, dataset_size):
        return self._performance_fair_weights(dataset_size)

