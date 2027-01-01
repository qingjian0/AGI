"""Replay-time probability preservation with reliability-gated old knowledge."""
import torch
from torch.nn import functional as F


def prediction_preservation(student, teacher, targets, mask, *, temperature=2.0, reliable_only=False):
    """Temperature-scaled KL on observed replay targets.

    The reliability gate uses only the replay label and the frozen teacher's
    top prediction. It is not an inference feature or an evaluation oracle.
    Teacher predictions at incorrect labels are not preserved by the gate.
    An entirely rejected teacher produces exact zero preservation gradient.
    """
    if student.shape != teacher.shape or student.shape[:-1] != targets.shape:
        raise ValueError("incompatible logits and target shapes")
    if mask.shape != targets.shape or mask.dtype != torch.bool or temperature <= 0:
        raise ValueError("invalid mask or temperature")
    teacher = teacher.detach()
    if reliable_only:
        mask = mask & (teacher.argmax(-1) == targets)
    if not mask.any():
        return student.sum() * 0.0
    log_student = F.log_softmax(student[mask] / temperature, dim=-1)
    prob_teacher = F.softmax(teacher[mask] / temperature, dim=-1)
    loss = F.kl_div(log_student, prob_teacher, reduction="batchmean") * temperature**2
    return loss
