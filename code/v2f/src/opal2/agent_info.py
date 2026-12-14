"""What OPAL's agent may be told beyond the base task description (S3, S4), and the parameter average behind S4.

OPAL copies the training script itself (train.py) into the agent's workspace (reference/training_script_train.py), and
the agent reads it. This module is not copied: nothing here reaches the agent unless train.py passes it in task_facts
(S3_FACTS with --facts s3, S4_FACTS with --avg-tau). So keep train.py free of the project's history (results,
analyses, plans, other runs): 2026-11-30 the agent of B1 (Spatial, S1-S3) noted the S4 code in the script, which also
held a comment about another run's decision log and the S4 text; B1 was stopped at about u100 and restarted after
those moved here.

S3 (2026-11-30): two general facts. The first is a published, general effect (Wu, Ren, Liao and Grosse, "Understanding
Short-Horizon Bias in Stochastic Meta-Optimization", ICLR 2018), with the loss pattern of constant-then-decay schedules
(Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations", NeurIPS 2024; added after
the Libero-10 decision log, where three cuts were each read as an improvement because the loss dropped right after
them); the second describes the model. Neither says how to set anything, and nothing in the text comes from this
project's runs (no learning rate, no result of the sweeps or of the ablations).

S4 (2026-11-30): avg_val_loss, the validation loss of an exponential moving average of the trained parameters
(ParamAverage), measured at every validation on the same frames with the same noise; S4_FACTS describes the reading
and one published, general fact (Defazio et al., "The Road Less Scheduled", NeurIPS 2024: averaged iterates can replace
a decaying schedule). It says nothing about how to set anything. The training never reads the average: it is copied
into the parameters only to measure avg_val_loss or to save it as an adapter (milestones/*/adapter_avg), and the
parameters get back their exact values right after (swapped_in). It is saved with every checkpoint (param_avg.pt), so
a resumed run continues it.

S4b (2026-12-01, --avg-trend <window>): with each avg_val_loss, the slope of a least-squares line through the averaged
readings of the last <window> updates (per 1000 updates) and the readings' scatter around it (avg_trend). Reason: the
Libero-10 run with S1-S4 started its cooldown early after two neighbouring averaged readings 179 updates apart looked
flat (0.1874 -> 0.1878) while the 1000-update trend was still falling.

S5 (2026-12-01, --branch-at): learning-rate branches (branches.py). At fixed updates the current program runs a few
hundred more updates once per factor (0.5, 1, 2 by default) with its parameter changes multiplied by the factor, on the
same batches and noise, and the averaged and current validation losses at the end are shown to the agent; then the state
is put back exactly. Reason: in every run so far the agent raised the learning rate 1.5-3x and stopped, writing that
nothing it measured separated "too low" from "too high"; success rates followed the learning rate's size (analysis
section 8). The facts below describe the measurement only; nothing in them comes from this project's runs.

S5-avg (2026-12-02, --branch-show avg): the agent is shown only the averaged reading of each branch; S5_AVG_FACTS
says so and why. Reason: with all three readings, M1's agent on Libero-10 took x2 although the averaged readings
improved monotonically up to x4, because x4's current reading and training loss were worse (24.0% against lr8e-4's
38.6%), and M1's agent on Spatial seed 1 kept x1. A ramp did not change this (C1c and C1c2, Spatial, static 1e-4
replay: with a 100-update ramp x4's readings at the end of its branch were those without a ramp, and x8 still
diverged). C0 (Libero-10) had found that the averaged reading ranks lr8e-4 above the original OPAL program at all 11
validations, as the final success rate does, while the current reading ranks them the other way every time; and
success rates early in training do not separate the learning rates on Libero-10 (u2000: lr8e-4 1.5%, 1e-4 2.5%).
The text describes the measurement only; nothing in it comes from this project's runs.
"""
import contextlib
import math

import torch

S3_FACTS = (
    " Two general facts. (1) Short-horizon bias (Wu et al., ICLR 2018): lowering the learning rate in the middle of "
    "training usually lowers the training and validation loss within a few hundred updates, because the updates "
    "become less noisy; that immediate drop does not show that the loss or the success rate after the last update "
    "will be better, since a run that keeps a higher learning rate for longer can still end lower once its learning "
    "rate is annealed. Readings taken soon after a learning-rate change therefore say little about that change's "
    "effect on the final result. This holds for success rates measured during training as well as for losses. "
    "Likewise, a loss that stalls at a fixed learning rate and then drops right after a cut is the usual pattern "
    "whether or not the cut improves the final result: with a constant learning rate followed by a final decay, the "
    "loss improves only slowly during the constant phase and drops sharply during the decay, and such runs end about "
    "as well as cosine schedules (Hägele et al., NeurIPS 2024). (2) action_heads are the only trained parameters that "
    "act directly on the action "
    "chunk and the flow-matching time: action_in_proj maps the noisy action chunk into the action expert, "
    "action_out_proj maps the expert's output to the predicted flow, and time_mlp_in and time_mlp_out embed the "
    "time; like the rest of the model they come from pretraining on other robots."
)

S4_FACTS = (
    " Also measured at every validation, and shown as avg_val_loss: the validation loss, on the same frames with the "
    "same noise, of an exponential moving average of the trained parameters (time constant {tau} updates, started from "
    "the initial parameters at update 0); it is only measured, the training never uses it. Averaging removes much of "
    "the noise of the updates, so this reading is closer to the loss the run would reach if its learning rate were "
    "annealed now (averaged iterates can stand in for a decaying schedule: Defazio et al., NeurIPS 2024); it lags the "
    "current parameters by about {tau} updates, so it reads higher than the validation loss while that still falls "
    "fast."
)

S5_AVG_FACTS = (
    " Learning-rate branches, at updates {at}: from the state reached at that update, the current program was run for "
    "{n} more updates once per factor ({factors}), on the same training batches and with the same noise each time, "
    "with every parameter change it made multiplied by the factor (for Adam- and SGD-type updates, the same as "
    "multiplying every learning rate by that factor); the training then continued from the saved state, unaffected, "
    "and none of these updates counts towards the run. Shown with the metrics: lr_branch_x<factor>_avg_val_loss, the "
    "validation loss of the averaged parameters at the end of the branch (same frames and noise as the validation), "
    "or lr_branch_x<factor>_diverged_at instead, if the branch's loss became non-finite. The current parameters' "
    "validation loss and the training loss at the end of a branch are not shown: they also carry the update noise, "
    "which grows with the learning rate, while over {n} updates the averaged reading shows which factor made more "
    "progress. The branches test the next {n} updates, not the best learning rate for the rest of the run."
)

S4B_FACTS = (
    " With each avg_val_loss come avg_val_trend_per_1000_updates and avg_val_trend_scatter: the slope of a straight "
    "line fitted by least squares to the avg_val_loss readings of the last {window} updates, as the change per 1000 "
    "updates, and the typical distance of those readings from the line. Two neighbouring readings can differ by about "
    "the scatter while the trend is unchanged."
)

S5_FACTS = (
    " Learning-rate branches, at updates {at}: from the state reached at that update, the current program was run for "
    "{n} more updates once per factor ({factors}), on the same training batches and with the same noise each time, "
    "with every parameter change it made multiplied by the factor (for Adam- and SGD-type updates, the same as "
    "multiplying every learning rate by that factor); the training then continued from the saved state, unaffected, "
    "and none of these updates counts towards the run. Shown with the metrics: lr_branch_x<factor>_avg_val_loss and "
    "lr_branch_x<factor>_val_loss, the validation loss of the averaged and of the current parameters at the end of the "
    "branch (same frames and noise as the validation), and lr_branch_x<factor>_train_loss, the mean training loss of "
    "the branch's last 50 updates (lr_branch_x<factor>_diverged_at instead, if its loss became non-finite). Over {n} "
    "updates the averaged reading shows which factor made more progress, while the current parameters' reading also "
    "carries the update noise, which grows with the learning rate. The branches test the next {n} updates, not the best "
    "learning rate for the rest of the run."
)


def avg_trend(history, window):
    """(slope per 1000 updates, scatter, readings) of a least-squares line through the (update, avg_val_loss) readings
    of the last `window` updates (the newest reading's update minus window, exclusive), or None below 3 readings."""
    if not history:
        return None
    last = history[-1][0]
    pts = [(u, v) for u, v in history if u > last - window]
    n = len(pts)
    if n < 3:
        return None
    mu = sum(u for u, _ in pts) / n
    mv = sum(v for _, v in pts) / n
    suu = sum((u - mu) ** 2 for u, _ in pts)
    if suu <= 0:
        return None
    slope = sum((u - mu) * (v - mv) for u, v in pts) / suu
    ssr = sum((v - (mv + slope * (u - mu))) ** 2 for u, v in pts)
    return slope * 1000.0, math.sqrt(ssr / (n - 2)), n


class ParamAverage:
    """An exponential moving average (float32, on the card) of the trained parameters, updated after every update."""

    def __init__(self, policy, tau):
        named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        self.tau = int(tau)
        with torch.no_grad():
            self.avg = [p.detach().float().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self.avg, [p.detach().float() for p in self.params], 1.0 / self.tau)

    @contextlib.contextmanager
    def swapped_in(self):
        with torch.no_grad():
            saved = [p.detach().clone() for p in self.params]
            for p, a in zip(self.params, self.avg):
                p.copy_(a)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, s in zip(self.params, saved):
                    p.copy_(s)

    def state_dict(self):
        return {"tau": self.tau, "avg": {n: a.detach().cpu() for n, a in zip(self.names, self.avg)}}

    def load_state_dict(self, state):
        avg = state["avg"]
        if set(avg) != set(self.names) or int(state["tau"]) != self.tau:
            raise SystemExit(f"parameter average: saved tau {state['tau']} / {len(avg)} tensors, this run tau "
                             f"{self.tau} / {len(self.names)} tensors (differing names, first 5: "
                             f"{sorted(set(avg) ^ set(self.names))[:5]})")
        with torch.no_grad():
            for n, a in zip(self.names, self.avg):
                a.copy_(avg[n])
