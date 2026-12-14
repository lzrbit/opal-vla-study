"""Learning-rate branches (S5, --branch-at): from the state reached at a given update, the current update rule (OPAL's
program) runs `length` more updates once per factor, on the same batches and with the same random numbers, with every
parameter change it makes multiplied by the factor (for Adam- and SGD-type rules the same as multiplying every learning
rate by it), and the validation loss of the current and of the averaged parameters (S4) is measured at the end of each
branch. With ramp > 0 the factor grows linearly from 1 to its value over the branch's first `ramp` updates
(update i of the branch, counted from 1, uses 1 + (factor - 1) * min(1, i / ramp)) instead of applying at once. Then the saved state is put back and the training continues exactly as it would have without the branches.

Saved and put back: the trained parameters, the rule's state (its state_dict(), loaded under
programs.keep_param_group_identity() as OPAL itself does to undo a skipped update, misc/skip.py), the state and the
hyperparameters of the training script's optimizer, its scheduler, the parameter average, and the random number
generators (Python, NumPy, torch CPU and CUDA). The rule's step is called directly (rule.step(grads, update[, ctx]), as
OPAL calls it), not through the wrapper's step(): no decision, analysis or record of OPAL sees the branch updates.
After the last branch the parameters, the rule's state, the optimizer, the scheduler, the average and the generators
are compared with the saved copies; a difference stops the run (RuntimeError) instead of letting it go on from a
changed state."""
import inspect
import math
import random
import time
import types

import numpy as np
import torch

from . import data as D


def clone(obj):
    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone(v) for v in obj)
    return obj


def first_difference(a, b, where="state"):
    """None if a and b hold the same values (tensors bit for bit), else where they first differ."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return None if np.array_equal(a, b) else where
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return where
        if a.shape != b.shape or a.dtype != b.dtype:
            return f"{where} (shape/dtype)"
        return None if torch.equal(a.detach().cpu(), b.detach().cpu()) else where
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{where} (keys)"
        for k in a:
            d = first_difference(a[k], b[k], f"{where}.{k}")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{where} (length)"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{where}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return None
    return None if a == b else where


def takes_ctx(rule):
    try:
        params = [p for p in inspect.signature(rule.step).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError):
        return False
    return len(params) >= 3


def _devices(obj):
    if torch.is_tensor(obj):
        return obj.device
    if isinstance(obj, dict):
        return {k: _devices(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_devices(v) for v in obj]
    return None


def _to_devices(obj, devs):
    if torch.is_tensor(obj):
        return obj.to(devs) if isinstance(devs, torch.device) else obj
    if isinstance(obj, dict):
        return {k: _to_devices(v, devs.get(k) if isinstance(devs, dict) else None) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        out = [_to_devices(v, devs[i] if isinstance(devs, list) and i < len(devs) else None) for i, v in enumerate(obj)]
        return out if isinstance(obj, list) else tuple(out)
    return obj


class Snapshot:
    """Everything a branch can change, saved on the card (the rule's state as its own state_dict, cloned)."""

    def __init__(self, opt, optimizer, scheduler, avg):
        from opal import programs

        self.opt, self.optimizer, self.scheduler, self.avg = opt, optimizer, scheduler, avg
        self.programs = programs
        self.rule = opt.updater
        self.params = [p.detach().clone() for _, p in opt.named]
        with programs.keep_param_group_identity():
            state = self.rule.state_dict()
        self.rule_state, self.rule_devs = clone(state), _devices(state)
        self.opt_state = [(p, st, {k: (v, clone(v)) for k, v in st.items()}) for p, st in optimizer.state.items()]
        self.opt_groups = [{k: clone(v) for k, v in g.items() if k != "params"} for g in optimizer.param_groups]
        self.sched = clone(scheduler.state_dict())
        self.avg_values = [a.clone() for a in avg.avg]
        self.rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state())

    def set_rng(self):
        random.setstate(self.rng[0])
        np.random.set_state(self.rng[1])
        torch.set_rng_state(self.rng[2])
        torch.cuda.set_rng_state(self.rng[3])

    @torch.no_grad()
    def restore(self):
        for (_, p), s in zip(self.opt.named, self.params):
            p.copy_(s)
            p.grad = None
        with self.programs.keep_param_group_identity():
            self.rule.load_state_dict(_to_devices(clone(self.rule_state), self.rule_devs))
        self.optimizer.state.clear()  # in place, keeping the tensors the optimizer (and a rule) may refer to
        for p, st, vals in self.opt_state:
            st.clear()
            for k, (v, c) in vals.items():
                if torch.is_tensor(v):
                    v.copy_(c)
                    st[k] = v
                else:
                    st[k] = c
            self.optimizer.state[p] = st
        for g, saved in zip(self.optimizer.param_groups, self.opt_groups):
            for k in [k for k in g if k != "params" and k not in saved]:
                del g[k]
            g.update(clone(saved))
        self.scheduler.load_state_dict(clone(self.sched))
        for a, s in zip(self.avg.avg, self.avg_values):
            a.copy_(s)
        self.set_rng()

    def check(self):
        """Where the live state differs from the saved one, or None."""
        if self.opt.updater is not self.rule:
            return "the wrapper's rule object changed"
        for (n, p), s in zip(self.opt.named, self.params):
            if not torch.equal(p.detach(), s):
                return f"parameter {n}"
        with self.programs.keep_param_group_identity():
            d = first_difference(self.rule.state_dict(), self.rule_state, "rule")
        if d:
            return d
        for p, st, vals in self.opt_state:
            d = first_difference({k: v for k, v in self.optimizer.state[p].items()},
                                 {k: c for k, (_, c) in vals.items()}, "optimizer.state")
            if d:
                return d
        d = first_difference([{k: v for k, v in g.items() if k != "params"} for g in self.optimizer.param_groups],
                             self.opt_groups, "optimizer.param_groups")
        if d:
            return d
        d = first_difference(self.scheduler.state_dict(), self.sched, "scheduler")
        if d:
            return d
        for a, s in zip(self.avg.avg, self.avg_values):
            if not torch.equal(a, s):
                return "parameter average"
        now = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state())
        if now[0] != self.rng[0] or first_difference(list(now[1]), list(self.rng[1]), "numpy rng") \
                or not torch.equal(now[2], self.rng[2]) or not torch.equal(now[3], self.rng[3]):
            return "random number generators"
        return None


def _stop_workers(loader):
    it = getattr(loader, "_iterator", None)  # persistent workers live with the loader's iterator
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()
    loader._iterator = None


def run(done, factors, length, *, opt, optimizer, scheduler, avg, policy, preprocessor, train_ds, batch, grad_accum,
        data_seed, workers, validate, interrupted, log, ramp=0):
    """The branches from the state after update `done`; returns {"from_update", "updates", "arms": [...]} or None if
    interrupted (the state is put back either way)."""
    snap = Snapshot(opt, optimizer, scheduler, avg)
    rule = snap.rule
    with_ctx = takes_ctx(rule)
    can_skip = bool(getattr(rule, "can_skip", False))
    named = opt.named
    arms, aborted = [], False
    # the batches the training itself takes next (the sampler is a function of the sample position)
    loader = D.train_loader(train_ds, batch, data_seed, done * batch * grad_accum, workers)
    try:
        for factor in factors:
            it = iter(loader)  # restarts at the same position; draws a worker seed from the CPU generator,
            snap.restore()     # so the generators are set after it: every branch draws the training's noise and time
            t0 = time.time()
            losses, diverged_at, failed = [], None, None
            for i in range(length):
                if interrupted():
                    aborted = True
                    break
                u = done + i + 1  # the update number the wrapper would pass for this update
                loss_sum = 0.0
                for _ in range(grad_accum):
                    b = preprocessor(D.images_to_float(next(it)))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss, _ = policy(b)
                    (loss / grad_accum).backward()
                    loss_sum = loss_sum + loss.detach().float()
                mean_loss = loss_sum / grad_accum
                losses.append(mean_loss)
                grads = {n: p.grad for n, p in named}
                before = [p.detach().clone() for _, p in named] if factor != 1 or can_skip else None
                if can_skip:
                    from opal import programs
                    with programs.keep_param_group_identity():
                        pre = rule.state_dict()
                        pre_state, pre_devs = clone(pre), _devices(pre)
                args = (grads, u, types.SimpleNamespace(loss=mean_loss.reshape(()).clone(), update=u,
                                                       skipped_in_a_row=0)) if with_ctx else (grads, u)
                try:
                    ret = rule.step(*args)
                except Exception as exc:  # the rule fails on this branch: report it, keep the others
                    failed = f"update {u}: {type(exc).__name__}: {str(exc)[:200]}"
                    break
                with torch.no_grad():
                    if can_skip and ret is not None and ret is not False and bool(ret):
                        for (_, p), q in zip(named, before):  # undone, as OPAL does for a skipped update
                            p.copy_(q)
                        from opal import programs
                        with programs.keep_param_group_identity():
                            rule.load_state_dict(_to_devices(pre_state, pre_devs))
                    elif factor != 1:
                        f = factor if ramp <= 0 or i + 1 >= ramp else 1 + (factor - 1) * (i + 1) / ramp
                        for (_, p), q in zip(named, before):
                            p.sub_(q).mul_(f).add_(q)
                    avg.update()
                for _, p in named:
                    p.grad = None
                scheduler.step()
                if (i + 1) % 25 == 0 and not bool(torch.isfinite(torch.stack(losses[-25:])).all()):
                    bad = torch.stack(losses).isfinite().logical_not().nonzero()
                    diverged_at = done + 1 + int(bad[0])
                    break
            if aborted:
                break
            arm = {"factor": factor, "updates_run": len(losses), "sec": round(time.time() - t0, 1)}
            vals = torch.stack(losses).tolist() if losses else []
            finite = [v for v in vals if math.isfinite(v)]
            if failed:
                arm["failed"] = failed
            elif diverged_at is not None:
                arm["diverged_at"] = diverged_at
            else:
                arm["val_loss"] = validate()
                with avg.swapped_in():
                    arm["avg_val_loss"] = validate()
                arm["train_loss_last50"] = sum(vals[-50:]) / len(vals[-50:])
            if finite:
                arm["train_loss_max"] = max(finite)
            log(f"branch x{factor:g} from u{done}: " + ", ".join(
                f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in arm.items() if k != "factor"))
            arm["train_losses"] = vals  # every update's loss (records only), e.g. to check the x1 branch against
            arms.append(arm)            # the training's own next updates
            del it
    finally:
        _stop_workers(loader)
        del loader
        snap.restore()
        torch.cuda.empty_cache()
    problem = snap.check()
    if problem:
        raise RuntimeError(f"learning-rate branches at update {done}: the state was not put back exactly ({problem})")
    if aborted:
        return None
    return {"from_update": done, "updates": length, "arms": arms, **({"ramp": ramp} if ramp > 0 else {})}


def shown(result):
    """The branch result as flat numbers for opt.log (which keeps scalars only)."""
    out = {"lr_branch_from_update": result["from_update"], "lr_branch_updates": result["updates"]}
    for arm in result["arms"]:
        key = f"lr_branch_x{arm['factor']:g}"
        if "diverged_at" in arm:
            out[f"{key}_diverged_at"] = arm["diverged_at"]
        elif "failed" in arm:
            out[f"{key}_failed_after_updates"] = arm["updates_run"]
        else:
            out[f"{key}_avg_val_loss"] = arm["avg_val_loss"]
            out[f"{key}_val_loss"] = arm["val_loss"]
            out[f"{key}_train_loss"] = arm["train_loss_last50"]
    return out
