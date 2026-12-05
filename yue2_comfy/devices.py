"""Choosing which accelerator the song is generated on.

One spelling, and it has to survive a saved workflow moving between machines:

==========  =================================================================
``auto``    whatever ComfyUI itself is using
``cuda:N``  a specific CUDA ordinal
``xpu:N``   a specific XPU ordinal (Intel Arc and other Level-Zero devices)
``cpu``     no GPU at all; correct, and about an hour per song
==========  =================================================================

The values are deliberately plain. A label carrying the card's model name would
read better and would break every saved workflow the day the card is replaced.

Ported from the MiniMax-H3 Prompt Rewriter pack, minus the llama.cpp helpers.
torch is imported inside the functions so this module is safe to import while
ComfyUI is still building its node list.

CUDA and XPU are treated the same everywhere the rest of the pack asks this
module a question; only the spelling in a workflow and the torch namespace
behind it differ. ``torch.xpu`` is absent from a build without XPU, so every
probe is guarded and an old build simply sees no XPU device.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

AUTO = "auto"
CPU = "cpu"
CUDA = "cuda"
XPU = "xpu"

ACCELERATORS = (CUDA, XPU)
"""The device types that are a card rather than the processor."""

PREFIXES = {CUDA: "cuda:", XPU: "xpu:"}
PREFIX = PREFIXES[CUDA]
"""The CUDA spelling, kept for the callers that only ever knew one kind of card."""


def _torch():
    import torch

    return torch


def _module(torch, kind: str):
    """``torch.cuda`` or ``torch.xpu``, or None when this build has no such namespace."""
    return getattr(torch, kind, None) if kind in ACCELERATORS else None


def _available(torch, kind: str) -> bool:
    module = _module(torch, kind)
    if module is None:
        return False
    try:
        return bool(module.is_available())
    except Exception:
        return False


def count(kind: str = CUDA) -> int:
    """How many devices of ``kind`` this process can see.

    Note *this process*: ComfyUI started with ``--cuda-device 1`` sets
    CUDA_VISIBLE_DEVICES, so there is exactly one visible device and it is
    numbered 0. OneAPI's ``ZE_AFFINITY_MASK`` plays the same part on XPU.
    """
    try:
        torch = _torch()
        if not _available(torch, kind):
            return 0
        return int(_module(torch, kind).device_count())
    except Exception:
        log.debug("[yue2_comfy.devices.count] no %s visible", kind, exc_info=True)
        return 0


def describe(index: int, kind: str = CUDA) -> str:
    """"NVIDIA GeForce RTX 5090, 32.0 GB", or "" when it cannot be read."""
    try:
        torch = _torch()
        module = _module(torch, kind)
        name = module.get_device_name(index)
        total = module.get_device_properties(index).total_memory / 1024 ** 3
        return "{}, {:.1f} GB".format(name, total)
    except Exception:
        log.debug("[yue2_comfy.devices.describe] %s:%s unreadable", kind, index, exc_info=True)
        return ""

_CHOICES = None
_TOOLTIP = None


def device_specs() -> list:
    """Every explicit card this build can offer, in a stable spelling."""
    specs = []
    for kind in ACCELERATORS:
        specs += [PREFIXES[kind] + str(index) for index in range(count(kind))]
    return specs


def choices() -> list:
    """The values offered by the options node, in a stable spelling."""
    global _CHOICES
    if _CHOICES is None:
        _CHOICES = [AUTO] + device_specs() + [CPU]
    return list(_CHOICES)


def tooltip() -> str:
    global _TOOLTIP
    if _TOOLTIP is not None:
        return _TOOLTIP
    lines = [
        "Which device generates the song. 'auto' follows ComfyUI.",
        "",
        "Pick a second card and two things change: the model no longer competes "
        "with ComfyUI's own for VRAM, and 'keep_model_loaded' becomes worth "
        "turning on, because nothing has to be evicted to make room.",
        "",
        "Two YuE2 nodes with different devices in one graph will reload 6.8 GB on "
        "every run, because the loaded model is cached per device.",
        "",
        "'cpu' works and takes roughly an hour per song.",
    ]
    found = []
    for kind in ACCELERATORS:
        found += ["  " + PREFIXES[kind] + str(index) + " -- " + (describe(index, kind) or "unreadable")
                  for index in range(count(kind))]
    if found:
        lines += ["", "Visible here:"] + found
    else:
        lines += ["", "No CUDA or XPU device is visible to ComfyUI, so only 'cpu' will do anything."]
    _TOOLTIP = "\n".join(lines)
    return _TOOLTIP


def parse(spec: str):
    """``(kind, ordinal)`` for a device spec, or None for 'auto' and 'cpu'."""
    spec = (spec or AUTO).strip().lower()
    for kind, prefix in PREFIXES.items():
        if spec.startswith(prefix):
            try:
                ordinal = int(spec[len(prefix):])
            except ValueError:
                return None
            return (kind, ordinal) if ordinal >= 0 else None
    return None


def index(spec: str):
    """The ordinal of an explicit CUDA or XPU device, or None for 'auto' and 'cpu'.

    The kind is dropped here because the two callers that ask -- a llama.cpp
    device name and an offload decision -- either do not care or ask ``parse``
    when they do.
    """
    found = parse(spec)
    return None if found is None else found[1]


def kind_of(spec: str):
    """'cuda', 'xpu', or None for 'auto' and 'cpu'."""
    found = parse(spec)
    return None if found is None else found[0]


def is_cpu(spec: str) -> bool:
    return (spec or AUTO).strip().lower() == CPU


def is_accelerator(device) -> bool:
    """Whether ``device`` is a CUDA or XPU device."""
    return getattr(device, "type", None) in ACCELERATORS


def accelerator(device):
    """The torch namespace (``torch.cuda`` or ``torch.xpu``) behind ``device``, or None."""
    return _module(_torch(), getattr(device, "type", None))


CPU_NOTICE = ("This run is on the CPU, which takes about an hour for a song. "
              "Point 'device' at a CUDA or XPU card if this machine has one.")


def cpu_notice(spec: str):
    """What to say when a run is about to happen on the CPU, or None when it is not.

    'auto' is the spelling that surprises people: on a machine whose CUDA or
    XPU is missing or broken it resolves to the CPU, and the run then takes an
    hour without ever saying why. Refusing instead would be worse -- upstream
    supports the CPU, and a mode somebody deliberately chose should run -- so
    the run goes ahead and says what it is doing. The tooltip carries the same
    sentence, but a tooltip is read before the choice, not after it.
    """
    try:
        device = resolve(spec)
    except Exception:
        log.debug("[yue2_comfy.devices.cpu_notice] device unreadable", exc_info=True)
        return None
    return CPU_NOTICE if getattr(device, "type", None) == CPU else None


def validate(spec: str) -> str:
    """Return the spec, refusing one this machine cannot honour.

    Refused rather than quietly demoted to 'auto': a workflow moved from a
    two-card machine asks for a card that is not there, and silently running on
    the wrong one is how somebody's video model gets evicted mid-batch.
    """
    spec = (spec or AUTO).strip() or AUTO
    found = parse(spec)
    if found is None:
        if spec.lower() in (AUTO, CPU):
            return spec.lower()
        raise ValueError(
            "'{}' is not a device. Use '{}', '{}', 'cuda:N' or 'xpu:N' for a card.".format(
                spec, AUTO, CPU))
    kind, ordinal = found
    visible = count(kind)
    if ordinal >= visible:
        names = ", ".join(PREFIXES[kind] + str(i) for i in range(visible)) or "none"
        raise RuntimeError(
            "This workflow asks for '{}', but ComfyUI can see {} {} device{} ({}). "
            "Pick one that exists, or '{}'.".format(
                spec, visible if visible else "no", kind.upper(),
                "" if visible == 1 else "s", names, AUTO))
    return spec.lower()


def resolve(spec: str):
    """The torch.device a run should use, with 'auto' asking ComfyUI."""
    torch = _torch()
    spec = (spec or AUTO).strip().lower()
    if spec == CPU:
        return torch.device("cpu")
    found = parse(spec)
    if found is not None:
        kind, ordinal = found
        return torch.device(kind, ordinal)
    try:
        import comfy.model_management as mm

        return mm.get_torch_device()
    except Exception:
        log.debug("[yue2_comfy.devices.resolve] no comfy device", exc_info=True)
    for kind in ACCELERATORS:
        if _available(torch, kind):
            return torch.device(kind, _module(torch, kind).current_device())
    return torch.device("cpu")


def llama_arguments(spec: str) -> list:
    """The device part of an llama.cpp command line.

    'auto' adds nothing at all, which lets llama.cpp make its own choice -- it
    is the only one of the three that knows whether this build has a SYCL
    device, a CUDA one, a Vulkan one or neither. llama.cpp spells an Intel
    GPU's backend SYCL, not XPU.
    """
    if is_cpu(spec):
        return ["--device", "none"]
    found = parse(spec)
    if found is None:
        return []
    kind, ordinal = found
    return ["--device", ("SYCL" if kind == XPU else "CUDA") + str(ordinal)]


def layers_for(spec: str, gpu_layers: int) -> int:
    """The offload count once the device has had its say."""
    return 0 if is_cpu(spec) else int(gpu_layers)


def shares_comfy_device(spec: str) -> bool:
    """Would this run compete with ComfyUI's own models for VRAM?

    True for 'auto' -- the safe assumption. False only when the answer is
    definitely no, so an unreadable ComfyUI device leaves the eviction in place
    rather than skipping it on a guess.
    """
    found = parse(spec)
    if found is None:
        return not is_cpu(spec)
    kind, ordinal = found
    try:
        import comfy.model_management as mm

        current = mm.get_torch_device()
    except Exception:
        log.debug("[yue2_comfy.devices.shares_comfy_device] no comfy device", exc_info=True)
        return True
    if getattr(current, "type", None) != kind:
        return False
    return (current.index or 0) == ordinal


def mem_get_info(device) -> tuple:
    """``(free, total)`` bytes on ``device``, from the namespace that owns it."""
    module = accelerator(device)
    if module is None:
        raise RuntimeError("{} is not an accelerator".format(device))
    return module.mem_get_info(device)


def empty_cache(device=None) -> None:
    """Give back the allocator's cached blocks, on ``device`` or on every card this build has.

    Called without a device from unload paths that do not know which card the
    weights were on. Failures are swallowed: a courtesy to the next allocation
    must never become the reason a run stops.
    """
    try:
        torch = _torch()
    except Exception:
        return
    kinds = [getattr(device, "type", None)] if device is not None else list(ACCELERATORS)
    for kind in kinds:
        module = _module(torch, kind)
        if module is None:
            continue
        try:
            module.empty_cache()
        except Exception:
            log.debug("[yue2_comfy.devices.empty_cache] %s cache not emptied", kind,
                      exc_info=True)
