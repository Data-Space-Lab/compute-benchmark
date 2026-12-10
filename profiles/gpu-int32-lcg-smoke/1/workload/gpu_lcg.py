#!/usr/bin/python3
"""gpu-int32-lcg workload, version 1: 32-bit integer throughput on one NVIDIA GPU.

The kernel is PTX (ISA 6.0, target sm_70: NVIDIA V100 and every later GPU),
compiled by the NVIDIA driver at run time and launched through the CUDA
driver API (libcuda.so.1) with ctypes. No CUDA toolkit, compiler or Python
package is needed on the node: only the driver.

Work: 1,048,576 GPU threads (4,096 blocks of 256) each advance four
independent 32-bit linear congruential chains, x = A_s * x + C_s mod 2**32.
One Compute Work Unit (CWU) is one kernel launch in which every chain takes
262,144 (2**18) steps: 2**40 32-bit multiply-adds in all. A run performs
--units launches on the same state. Integer arithmetic makes the final state
exact on every GPU, so the output is deterministic. Each chain is a
dependent sequence; the four chains per thread and the 1M threads give the
GPU the parallelism to hide latency.

Usage (from the DIL execution helper): gpu_lcg.py --units N
"""

import array
import ctypes
import hashlib
import json
import os
import sys

DOMAIN = b"compute-benchmark/gpu-int32-lcg/1\x00"
BLOCKS = 4096
THREADS_PER_BLOCK = 256
THREADS = BLOCKS * THREADS_PER_BLOCK
STREAMS = 4
UNROLL = 8
STEPS_PER_UNIT = 1 << 18
MASK = 0xFFFFFFFF
# Full-period LCG constants modulo 2**32 (A = 1 mod 4, C odd).
MULTIPLIERS = (1664525, 214013, 134775813, 1103515245)
INCREMENTS = (1013904223, 2531011, 2654435769, 12345)
MAX_UNITS = 1_000_000
MINIMUM_COMPUTE_CAPABILITY = (7, 0)
SAMPLED_THREADS = 64

PTX = r"""
.version 6.0
.target sm_70
.address_size 64

.visible .entry cwu_lcg4(
    .param .u64 p_state,
    .param .u32 p_rounds
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<5>;

    ld.param.u64 %rd1, [p_state];
    ld.param.u32 %r1, [p_rounds];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    mul.wide.u32 %rd3, %r5, 16;
    add.u64 %rd4, %rd2, %rd3;
    ld.global.v4.u32 {%r6, %r7, %r8, %r9}, [%rd4];
    mov.u32 %r10, 1664525;
    mov.u32 %r11, 214013;
    mov.u32 %r12, 134775813;
    mov.u32 %r13, 1103515245;
    mov.u32 %r14, 1013904223;
    mov.u32 %r15, 2531011;
    mov.u32 %r16, 2654435769;
    mov.u32 %r17, 12345;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra DONE;
LOOP:
""" + "".join(
    "    mad.lo.u32 %r6, %r6, %r10, %r14;\n"
    "    mad.lo.u32 %r7, %r7, %r11, %r15;\n"
    "    mad.lo.u32 %r8, %r8, %r12, %r16;\n"
    "    mad.lo.u32 %r9, %r9, %r13, %r17;\n"
    for _ in range(UNROLL)
) + r"""    sub.u32 %r1, %r1, 1;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra LOOP;
DONE:
    st.global.v4.u32 [%rd4], {%r6, %r7, %r8, %r9};
    ret;
}
"""


def fail(message):
    print(f"gpu-int32-lcg: {message}", file=sys.stderr)
    sys.exit(2)


def parse(argv):
    if len(argv) != 2 or argv[0] != "--units" or not argv[1].isdigit():
        fail("usage: gpu_lcg.py --units N")
    units = int(argv[1])
    if not 1 <= units <= MAX_UNITS:
        fail(f"units must be between 1 and {MAX_UNITS}")
    return units


def seed():
    with open(os.environ["DIL_INPUT_INDEX"], "rb") as stream:
        index = json.load(stream)
    records = index.get("inputs", {}).get("seed", [])
    if len(records) != 1:
        fail("exactly one 'seed' input is required")
    with open(records[0]["path"], "rb") as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != records[0]["sha256"]:
        fail("the seed input does not match its digest")
    return data


def initial_states(seed_bytes):
    """Thread t, stream s starts at ((t * 0x9E3779B9 + K[s]) mod 2**32) ^ K[s + 4]."""
    key = hashlib.sha256(DOMAIN + seed_bytes).digest()
    words = [int.from_bytes(key[4 * i:4 * i + 4], "little") for i in range(8)]
    states = array.array("I", bytes(4 * STREAMS * THREADS))
    for s in range(STREAMS):
        add, xor = words[s], words[s + 4]
        states[s::STREAMS] = array.array(
            "I", (((t * 0x9E3779B9 + add) & MASK) ^ xor for t in range(THREADS)))
    return states


def advance(steps, s):
    """(a, c) with x -> a * x + c equal to ``steps`` steps of chain ``s``."""
    a, c = 1, 0
    base_a, base_c = MULTIPLIERS[s], INCREMENTS[s]
    while steps:
        if steps & 1:
            a, c = (base_a * a) & MASK, (base_a * c + base_c) & MASK
        base_a, base_c = (base_a * base_a) & MASK, (base_a * base_c + base_c) & MASK
        steps >>= 1
    return a, c


def little_endian(states):
    if sys.byteorder != "little":
        states = array.array("I", states)
        states.byteswap()
    return states.tobytes()


def result_document(units, final):
    data = little_endian(final)
    return {
        "blocks": BLOCKS,
        "final": hashlib.sha256(data).hexdigest(),
        "first": list(final[:8]),
        "stepsPerUnit": STEPS_PER_UNIT,
        "streams": STREAMS,
        "threads": THREADS,
        "threadsPerBlock": THREADS_PER_BLOCK,
        "units": units,
        "workload": "gpu-int32-lcg",
        "workloadVersion": "1",
    }


class Cuda:
    """The few CUDA driver API calls the benchmark needs."""

    def __init__(self):
        try:
            self.lib = ctypes.CDLL("libcuda.so.1")
        except OSError:
            fail("the NVIDIA driver (libcuda.so.1) is not available on this node")

    def __call__(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result != 0:
            text = ctypes.c_char_p()
            self.lib.cuGetErrorName(result, ctypes.byref(text))
            fail(f"{name} failed: {(text.value or b'?').decode()} ({result})")

    def has(self, name):
        return hasattr(self.lib, name)


def run_on_gpu(states, units):
    # Compile the PTX every time, without the driver's on-disk cache.
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    cuda = Cuda()
    cuda("cuInit", ctypes.c_uint(0))
    count = ctypes.c_int()
    cuda("cuDeviceGetCount", ctypes.byref(count))
    if count.value < 1:
        fail("no NVIDIA GPU is visible to the job")
    device = ctypes.c_int()
    cuda("cuDeviceGet", ctypes.byref(device), ctypes.c_int(0))
    major, minor = ctypes.c_int(), ctypes.c_int()
    cuda("cuDeviceGetAttribute", ctypes.byref(major), ctypes.c_int(75), device)
    cuda("cuDeviceGetAttribute", ctypes.byref(minor), ctypes.c_int(76), device)
    name = ctypes.create_string_buffer(256)
    cuda("cuDeviceGetName", name, ctypes.c_int(256), device)
    print(f"gpu-int32-lcg: {name.value.decode(errors='replace')}, compute capability "
          f"{major.value}.{minor.value}", file=sys.stderr)
    if (major.value, minor.value) < MINIMUM_COMPUTE_CAPABILITY:
        fail("compute capability 7.0 (NVIDIA V100) or later is required")

    context = ctypes.c_void_p()
    cuda("cuDevicePrimaryCtxRetain", ctypes.byref(context), device)
    module = ctypes.c_void_p()
    pointer = ctypes.c_uint64()
    try:
        cuda("cuCtxSetCurrent", context)
        log = ctypes.create_string_buffer(8192)
        options = (ctypes.c_int * 2)(5, 6)  # CU_JIT_ERROR_LOG_BUFFER(_SIZE_BYTES)
        values = (ctypes.c_void_p * 2)(ctypes.addressof(log), len(log))
        image = ctypes.create_string_buffer(PTX.encode("ascii"))
        result = cuda.lib.cuModuleLoadDataEx(ctypes.byref(module), image,
                                             ctypes.c_uint(2), options, values)
        if result != 0:
            fail(f"the driver could not compile the kernel ({result}): "
                 f"{log.value.decode(errors='replace').strip()}")
        function = ctypes.c_void_p()
        cuda("cuModuleGetFunction", ctypes.byref(function), module, b"cwu_lcg4")
        size = len(states) * 4
        host = (ctypes.c_char * size).from_buffer(states)
        cuda("cuMemAlloc_v2", ctypes.byref(pointer), ctypes.c_size_t(size))
        cuda("cuMemcpyHtoD_v2", pointer, host, ctypes.c_size_t(size))
        rounds = ctypes.c_uint32(STEPS_PER_UNIT // UNROLL)
        parameters = (ctypes.c_void_p * 2)(ctypes.addressof(pointer), ctypes.addressof(rounds))
        for _ in range(units):
            cuda("cuLaunchKernel", function,
                 ctypes.c_uint(BLOCKS), ctypes.c_uint(1), ctypes.c_uint(1),
                 ctypes.c_uint(THREADS_PER_BLOCK), ctypes.c_uint(1), ctypes.c_uint(1),
                 ctypes.c_uint(0), ctypes.c_void_p(), parameters, ctypes.c_void_p())
        cuda("cuCtxSynchronize")
        cuda("cuMemcpyDtoH_v2", host, pointer, ctypes.c_size_t(size))
    finally:
        if pointer.value:
            cuda.lib.cuMemFree_v2(pointer)
        if module.value:
            cuda.lib.cuModuleUnload(module)
        release = ("cuDevicePrimaryCtxRelease_v2" if cuda.has("cuDevicePrimaryCtxRelease_v2")
                   else "cuDevicePrimaryCtxRelease")
        getattr(cuda.lib, release)(device)
    if sys.byteorder != "little":
        states.byteswap()  # the device wrote little-endian words
    return states


def check_sample(start, final, units):
    """A few threads recomputed on the CPU: a wrong kernel fails clearly."""
    steps = units * STEPS_PER_UNIT
    jumps = [advance(steps, s) for s in range(STREAMS)]
    stride = THREADS // SAMPLED_THREADS
    for t in range(0, THREADS, stride):
        for s in range(STREAMS):
            a, c = jumps[s]
            i = t * STREAMS + s
            if (a * start[i] + c) & MASK != final[i]:
                fail(f"thread {t} chain {s} differs from the exact result")


def main(argv):
    units = parse(argv)
    start = initial_states(seed())
    final = run_on_gpu(array.array("I", start), units)
    check_sample(start, final, units)
    output = os.path.join(os.environ["DIL_OUTPUT_DIR"], "result.json")
    with open(output, "w", encoding="ascii") as stream:
        stream.write(json.dumps(result_document(units, final), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
