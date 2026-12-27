//! Metal device / library / queue / PSO warmup — safe layer over `ffi`.
//!
//! `MetalContext` owns the system-default device, one command queue, the
//! AOT-compiled `beast.metallib` (loaded via `newLibraryWithData`), and a
//! lazily-filled PSO cache. Dispatches are synchronous (`waitUntilCompleted`)
//! in this crate's safe layer; the dual-command-buffer `MTLEvent`
//! `kick_end` pattern is provided by `dispatch_split` for the
//! Stage-2 pipeline shape (kick stage A, end stage B on a second buffer).

use crate::error::MetalError;
use crate::ffi;
use std::cell::RefCell;
use std::collections::HashMap;

pub const KERNEL_NAMES: &[&str] = &[
    "gemm_f32",
    "gemm_bf16",
    "gemm_q8_0",
    "gemm_q6_k",
    "gemm_q5_k",
    "gemm_iq2_xxs",
    "gemm_iq3_xxs",
    "gemm_iq2_s",
    "gemm_f32_m1",
    "gemm_bf16_m1",
    "gemm_q8_0_m1",
    "gemm_q6_k_m1",
    "gemm_q5_k_m1",
    "gemm_iq2_xxs_m1",
    "gemm_iq3_xxs_m1",
    "gemm_iq2_s_m1",
    "gemm_f32_batch",
    "gemm_bf16_batch",
    "gemm_q8_0_batch",
    "gemm_q6_k_batch",
    "gemm_q5_k_batch",
    "gemm_iq2_xxs_batch",
    "gemm_iq3_xxs_batch",
    "gemm_iq2_s_batch",
    "rmsnorm",
    "rmsnorm_weighted",
    "swiglu_clamp",
    "hc_pre",
    "hc_post",
    "topk_sram",
    "logits_minmax",
    "histogram_64",
    "quantize_q8_k",
    "axpy",
    "rope",
    "kv_append",
    "attn_decode",
    "attn_decode_hca",
    "attn_decode_batch",
    "attn_decode_hca_batch",
    "rope_batch",
    "gather_rows",
    "scatter_block",
    "wo_gather",
    "transpose_residual",
    "axpy_rows",
];

/// Binding of one `MTLBuffer` into a kernel argument slot.
#[derive(Clone)]
pub struct BufferBinding {
    pub buffer: ffi::Buffer,
    pub offset: usize,
    pub index: usize,
}

impl BufferBinding {
    pub fn new(buffer: ffi::Buffer, index: usize) -> Self {
        Self {
            buffer,
            offset: 0,
            index,
        }
    }
    pub fn at(buffer: ffi::Buffer, offset: usize, index: usize) -> Self {
        Self {
            buffer,
            offset,
            index,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// Process `phys_footprint` (Darwin `TASK_VM_INFO`), if queryable.
    pub phys_footprint: Option<u64>,
    /// `MTLDevice.currentAllocatedSize`.
    pub metal_allocated: usize,
    /// `MTLDevice.recommendedMaxWorkingSetSize`.
    pub recommended_max_working_set: u64,
    pub unified_memory: bool,
    pub apple9: bool,
    pub apple8: bool,
    pub max_threadgroup_memory: usize,
    pub max_threads_per_threadgroup: usize,
}

pub struct MetalContext {
    device: ffi::Device,
    queue: ffi::Queue,
    library: ffi::Library,
    psos: RefCell<HashMap<&'static str, ffi::Pso>>,
}

impl MetalContext {
    /// Create a context on the system-default device and load the AOT
    /// `beast.metallib` built by `build.rs`. Call `warmup()` to create all
    /// PSOs and validate dispatch before the first-token path.
    pub fn new() -> Result<Self, MetalError> {
        let device = ffi::system_default_device()?;
        let queue = ffi::new_command_queue(&device)?;
        let metallib: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/beast.metallib"));
        if metallib.is_empty() {
            return Err(MetalError::unavailable(
                "beast.metallib is empty (non-macOS build?)",
            ));
        }
        let library = ffi::new_library_with_data(&device, metallib)?;
        Ok(Self {
            device,
            queue,
            library,
            psos: RefCell::new(HashMap::new()),
        })
    }

    pub fn device_name(&self) -> String {
        ffi::device_name(&self.device)
    }

    pub fn memory_snapshot(&self) -> MemorySnapshot {
        MemorySnapshot {
            phys_footprint: ffi::phys_footprint_bytes(),
            metal_allocated: ffi::device_current_allocated_size(&self.device),
            recommended_max_working_set: ffi::device_recommended_max_working_set_size(&self.device),
            unified_memory: ffi::device_has_unified_memory(&self.device),
            apple9: ffi::device_supports_apple9(&self.device),
            apple8: ffi::device_supports_apple8(&self.device),
            max_threadgroup_memory: ffi::device_max_threadgroup_memory_length(&self.device),
            max_threads_per_threadgroup: ffi::device_max_threads_per_threadgroup_width(
                &self.device,
            ),
        }
    }

    /// Guard: fail if `phys_footprint` (when queryable) exceeds
    /// `max_phys_footprint_bytes`. Stage-2 budgets `output.weight` (~518 MiB)
    /// plus activations; the caller supplies the budget.
    pub fn check_phys_footprint_budget(
        &self,
        max_phys_footprint_bytes: u64,
    ) -> Result<(), MetalError> {
        if let Some(phys) = ffi::phys_footprint_bytes() {
            if phys > max_phys_footprint_bytes {
                return Err(MetalError::invalid(format!(
                    "phys_footprint {phys} exceeds budget {max_phys_footprint_bytes}"
                )));
            }
        }
        Ok(())
    }

    pub fn make_buffer(&self, bytes: &[u8]) -> Result<ffi::Buffer, MetalError> {
        ffi::new_buffer_with_bytes(&self.device, bytes)
    }

    pub fn make_buffer_len(&self, len: usize) -> Result<ffi::Buffer, MetalError> {
        ffi::new_buffer_with_length(&self.device, len)
    }

    pub fn buffer_write(
        &self,
        buffer: &ffi::Buffer,
        src: &[u8],
        offset: usize,
    ) -> Result<(), MetalError> {
        ffi::buffer_write(buffer, src, offset)
    }

    /// Pin `buffers` (weight + KV buffers; duplicates such as expert-stack
    /// views are deduplicated by identity) into one `MTLResidencySet`,
    /// commit it, request residency, and attach it to the command queue.
    /// Without this, `StorageModeShared` weight pages can be unwired during
    /// idle gaps between decode steps and fault back in on the next step.
    /// Returns the set, which the caller must keep alive for as long as
    /// residency is wanted. `Ok(None)` when `buffers` is empty.
    pub fn pin_resident_buffers(
        &self,
        buffers: &[ffi::Buffer],
    ) -> Result<Option<ffi::ResidencySet>, MetalError> {
        if buffers.is_empty() {
            return Ok(None);
        }
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let unique: Vec<&ffi::Buffer> = buffers
            .iter()
            .filter(|b| seen.insert(objc2::rc::Retained::as_ptr(&**b) as usize))
            .collect();
        let set = ffi::new_residency_set(&self.device, unique.len())?;
        for b in &unique {
            ffi::residency_set_add_buffer(&set, b);
        }
        ffi::residency_set_commit(&set);
        ffi::residency_set_request_residency(&set);
        ffi::queue_add_residency_set(&self.queue, &set);
        eprintln!(
            "metal: residency set pinned {} buffers ({} bytes) on the command queue",
            unique.len(),
            ffi::residency_set_allocated_size(&set)
        );
        Ok(Some(set))
    }

    pub fn buffer_read(
        &self,
        buffer: &ffi::Buffer,
        dst: &mut [u8],
        offset: usize,
    ) -> Result<(), MetalError> {
        ffi::buffer_read(buffer, dst, offset)
    }

    pub fn pso(&self, name: &'static str) -> Result<ffi::Pso, MetalError> {
        if let Some(pso) = self.psos.borrow().get(name) {
            return Ok(pso.clone());
        }
        let function = ffi::library_function(&self.library, name)?;
        let pso = ffi::new_compute_pipeline_state(&self.device, &function)?;
        self.psos.borrow_mut().insert(name, pso.clone());
        Ok(pso)
    }

    /// Create every PSO and run one tiny synchronous `gemm_f32` dispatch so
    /// the first real dispatch never pays PSO/JIT costs.
    pub fn warmup(&self) -> Result<(), MetalError> {
        for name in KERNEL_NAMES {
            self.pso(name)?;
        }
        // 1x2: w=[1,2], x=[3,4] -> 11 (result discarded; status checked).
        let w = self.make_buffer(&f32_bytes(&[1.0, 2.0]))?;
        let x = self.make_buffer(&f32_bytes(&[3.0, 4.0]))?;
        let y = self.make_buffer_len(4)?;
        self.dispatch_sync(
            "gemm_f32",
            &[
                BufferBinding::new(w, 0),
                BufferBinding::new(x, 1),
                BufferBinding::new(y, 2),
            ],
            &[1, 1, 2],
            1,
            1,
        )?;
        Ok(())
    }

    /// Encode + commit + wait for one kernel. `grid` is the total thread
    /// count (rounded up to a multiple of `tpg` by the caller convention;
    /// kernels guard out-of-range tids).
    pub fn dispatch_sync(
        &self,
        name: &'static str,
        buffers: &[BufferBinding],
        params: &[u32],
        grid: usize,
        tpg: usize,
    ) -> Result<(), MetalError> {
        let pso = self.pso(name)?;
        let cb = ffi::new_command_buffer(&self.queue)?;
        let enc = ffi::new_compute_encoder(&cb)?;
        ffi::encoder_set_pso(&enc, &pso);
        for b in buffers {
            ffi::encoder_set_buffer(&enc, &b.buffer, b.offset, b.index);
        }
        if !params.is_empty() {
            ffi::encoder_set_bytes(&enc, &u32_bytes(params), buffers.len());
        }
        ffi::encoder_dispatch_threads(&enc, (grid, 1, 1), (tpg, 1, 1));
        ffi::encoder_end(&enc);
        ffi::cb_commit(&cb);
        ffi::cb_wait_until_completed(&cb)
    }
}

pub trait Dispatch {
    fn dispatch(
        &self,
        name: &'static str,
        buffers: &[BufferBinding],
        params: &[u32],
        grid: usize,
        tpg: usize,
    ) -> Result<(), MetalError>;
}

impl Dispatch for MetalContext {
    fn dispatch(
        &self,
        name: &'static str,
        buffers: &[BufferBinding],
        params: &[u32],
        grid: usize,
        tpg: usize,
    ) -> Result<(), MetalError> {
        self.dispatch_sync(name, buffers, params, grid, tpg)
    }
}

/// One command buffer accumulating many kernel encodings. `commit()`
/// ends encoding, commits, and waits — the only synchronization point.
/// Host reads/writes of `StorageModeShared` buffers are safe between
/// `begin()` and `commit()` only for slices no encoded kernel touches
/// (nothing has been submitted yet); after `commit()` the GPU is idle.
pub struct Batch<'a> {
    ctx: &'a MetalContext,
    cb: ffi::CmdBuf,
    enc: RefCell<ffi::Encoder>,
}

impl<'a> Batch<'a> {
    pub fn begin(ctx: &'a MetalContext) -> Result<Self, MetalError> {
        let cb = ffi::new_command_buffer(&ctx.queue)?;
        let enc = ffi::new_compute_encoder(&cb)?;
        Ok(Self {
            ctx,
            cb,
            enc: RefCell::new(enc),
        })
    }

    pub fn encode(
        &self,
        name: &'static str,
        buffers: &[BufferBinding],
        params: &[u32],
        grid: usize,
        tpg: usize,
    ) -> Result<(), MetalError> {
        let pso = self.ctx.pso(name)?;
        let enc = self.enc.borrow();
        ffi::encoder_set_pso(&enc, &pso);
        for b in buffers {
            ffi::encoder_set_buffer(&enc, &b.buffer, b.offset, b.index);
        }
        if !params.is_empty() {
            ffi::encoder_set_bytes(&enc, &u32_bytes(params), buffers.len());
        }
        ffi::encoder_dispatch_threads(&enc, (grid, 1, 1), (tpg, 1, 1));
        Ok(())
    }

    /// End encoding, commit, and wait for completion.
    pub fn commit(self) -> Result<(), MetalError> {
        ffi::encoder_end(&self.enc.borrow());
        ffi::cb_commit(&self.cb);
        ffi::cb_wait_until_completed(&self.cb)
    }
}

impl Dispatch for Batch<'_> {
    fn dispatch(
        &self,
        name: &'static str,
        buffers: &[BufferBinding],
        params: &[u32],
        grid: usize,
        tpg: usize,
    ) -> Result<(), MetalError> {
        self.encode(name, buffers, params, grid, tpg)
    }
}

impl MetalContext {
    /// Dual-command-buffer `MTLEvent` `kick_end` pattern: `first` runs on
    /// command buffer A and signals the event, `second` waits on the event
    /// on command buffer B. Both buffers are committed; B is awaited.
    /// Returns the event's signaled value after completion.
    pub fn dispatch_split(
        &self,
        first: impl FnOnce(&ffi::Encoder),
        second: impl FnOnce(&ffi::Encoder),
    ) -> Result<u64, MetalError> {
        let event = ffi::new_event(&self.device)?;
        let cb1 = ffi::new_command_buffer(&self.queue)?;
        let enc1 = ffi::new_compute_encoder(&cb1)?;
        first(&enc1);
        ffi::encoder_end(&enc1);
        ffi::cb_encode_signal_event(&cb1, &event, 1);
        ffi::cb_commit(&cb1);

        let cb2 = ffi::new_command_buffer(&self.queue)?;
        ffi::cb_encode_wait_for_event(&cb2, &event, 1);
        let enc2 = ffi::new_compute_encoder(&cb2)?;
        second(&enc2);
        ffi::encoder_end(&enc2);
        ffi::cb_commit(&cb2);
        ffi::cb_wait_until_completed(&cb2)?;
        Ok(ffi::event_signaled_value(&event))
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&f| f.to_le_bytes()).collect()
}

pub fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

pub fn round_up(n: usize, multiple: usize) -> usize {
    if multiple == 0 {
        return n;
    }
    n.div_ceil(multiple) * multiple
}
