"""HAMH-PPO with behavior RNN state stored in replay.

This is the correct recurrent-state fix: the trainer now stores the input
hidden state h_in and the post-action hidden state h_out for each transition.
The PPO re-evaluation uses h_in for the current state and h_out for the next
state, instead of silently using zero hidden states.
"""
import torch

from common.registry import Registry

from .hamhppo import HAMHPPO, compute_advantage


@Registry.register_model('hamhppo_rec300_jinan')
@Registry.register_model('hamhppo_rec_smoke')
@Registry.register_model('hamhppo_rec300_hz')
@Registry.register_model('hamhppo_rec300_m16')
@Registry.register_model('hamhppo_rec300_ny16')
@Registry.register_model('hamhppo_rec300')
@Registry.register_model('hamhppo_rec')
@Registry.register_model('hamhppo_rec_jinan')
class HAMHPPORec(HAMHPPO):
    store_hidden = True

    def _pack_hidden(self, hidden_list):
        b = len(hidden_list)
        out = torch.zeros((b, self.sub_agents, self.rnn_hidden_dim),
                          dtype=torch.float32, device=self.device)
        for i, h in enumerate(hidden_list):
            if h is not None:
                out[i] = h.detach().to(self.device)
        return out.view(b * self.sub_agents, self.rnn_hidden_dim)

    def train(self, transition_buffer):
        max_episode_len = len(transition_buffer)
        b_t, b_tp, rewards, actions, act_log_prob, w_prob, l_phase, c_phase = \
            self._batchwise(transition_buffer)
        h_in_list = [dp[1][8] for dp in transition_buffer]
        h_out_list = [dp[1][9] for dp in transition_buffer]
        h_in = self._pack_hidden(h_in_list)
        h_out = self._pack_hidden(h_out_list)

        n_nodes = max_episode_len * self.sub_agents
        # Next-state actor distribution uses the stored post-action hidden state.
        _, _, w_dist_next = self.actor(b_tp.x, h_out, None)
        w_probs_next = w_dist_next.probs.detach()
        out_next = self.critic(x=b_tp.x, edge_index=b_tp.edge_index, train=False)
        out_next = (out_next * w_probs_next).sum(-1)
        target = rewards.view(-1, 1) + self.gamma * out_next.view(-1, 1)

        actions = actions.view(max_episode_len, self.sub_agents, 1).long()
        # As in the original HAMH code, detach the critic value before the
        # actor-side hyper-action reweighting so the critic and actor graphs
        # remain separate.
        out = self.critic(x=b_t.x, edge_index=b_t.edge_index, train=False)
        out = (out.detach() * w_prob.detach()).sum(-1).view(-1, 1)
        epochs = 15
        for _ in range(epochs):
            # Current-state actor distribution uses the stored behavior h_in.
            a_dist, _, w_dist = self.actor(b_t.x, h_in, None)
            new_probs = a_dist.probs
            new_w_probs = w_dist.probs
            out = (out.detach() * new_w_probs).sum(-1).view(-1, 1)

            td_error = (target.detach() - out).view(
                max_episode_len, self.sub_agents, -1).permute(1, 0, 2)
            adv = torch.empty((0), dtype=torch.float32).to(self.device)
            for item in td_error:
                advantage = compute_advantage(
                    self.gamma, self.lmbda, item.cpu()).to(self.device)
                adv = torch.cat((adv, advantage.view(-1, 1)), 0)
            adv = adv.view(self.sub_agents, max_episode_len, 1)
            advantage = adv.permute(1, 0, 2).contiguous().view(-1, 1)

            new_act_p = new_probs.view(max_episode_len, self.sub_agents, 8)
            new_log_probs = torch.log(
                torch.gather(new_act_p, dim=2, index=actions)).to(self.device)
            ratio = torch.exp(
                new_log_probs.view(-1, 1) - act_log_prob.detach().view(-1, 1))
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage
            log_new_w = torch.log(
                new_w_probs.view(max_episode_len, self.sub_agents, -1))
            w_entropy = -torch.sum(
                new_w_probs.view(max_episode_len, self.sub_agents, -1) * log_new_w,
                dim=2)
            actor_loss = torch.mean(-torch.min(surr1, surr2)) \
                + 0.01 * torch.mean(w_entropy)

            new_out = self.critic(x=b_t.x, edge_index=b_t.edge_index, train=True)
            # Use a second actor forward for the critic's detached weights; this
            # avoids reusing the actor graph tensor in both backward passes.
            _, _, w_dist_for_critic = self.actor(b_t.x, h_in, None)
            new_out = (new_out * w_dist_for_critic.probs.detach()).sum(-1).view(-1, 1)
            critic_loss = torch.mean((new_out - target.detach()).pow(2))
            self.critic_optimizer.zero_grad()
            self.actor_optimizer.zero_grad()
            critic_loss.backward(retain_graph=True)
            actor_loss.backward(retain_graph=True)
            self.critic_optimizer.step()
            self.actor_optimizer.step()

        return critic_loss.cpu().clone().detach().numpy()
