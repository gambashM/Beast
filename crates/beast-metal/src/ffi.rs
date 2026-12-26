//! Objective-C / Metal FFI — the ONLY module containing `unsafe`.
//!
//! Every function here has a safe signature; the unsafe Objective-C
//! calls are confined to this file. Safe wrappers in `context.rs` /
//! `kernels.rs` never write `unsafe` themselves. All bindings are
//! `objc2-metal 0.3.2` (not the deprecated `metal-rs` crate).
//!
//! On non-macOS targets this module is not compiled (see `lib.rs`).

use crate::error::MetalError;
use core::ffi::c_void;
use core::ptr::NonNull;
use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSUInteger};
use objc2_metal::MTLCommandEncoder as _;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLFunction, MTLLibrary,
    MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions, MTLSharedEvent, MTLSize,
};

pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;
pub type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
pub type Function = Retained<ProtocolObject<dyn MTLFunction>>;
pub type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type CmdBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
pub type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
pub type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;
pub type ResidencySet = Retained<ProtocolObject<dyn MTLResidencySet>>;

fn ns_error_detail(e: &objc2_foundation::NSError) -> String {
    e.localizedDescription().to_string()
}

pub fn system_default_device() -> Result<Device, MetalError> {
    MTLCreateSystemDefaultDevice()
        .ok_or_else(|| MetalError::unavailable("MTLCreateSystemDefaultDevice returned nil"))
}

pub fn device_name(device: &Device) -> String {
    device.name().to_string()
}

pub fn device_current_allocated_size(device: &Device) -> usize {
    device.currentAllocatedSize()
}

pub fn device_recommended_max_working_set_size(device: &Device) -> u64 {
    device.recommendedMaxWorkingSetSize()
}

pub fn device_max_threadgroup_memory_length(device: &Device) -> usize {
    device.maxThreadgroupMemoryLength()
}

pub fn device_max_threads_per_threadgroup_width(device: &Device) -> usize {
    device.maxThreadsPerThreadgroup().width
}

pub fn device_has_unified_memory(device: &Device) -> bool {
    device.hasUnifiedMemory()
}

pub fn device_supports_apple9(device: &Device) -> bool {
    device.supportsFamily(objc2_metal::MTLGPUFamily::Apple9)
}

pub fn device_supports_apple8(device: &Device) -> bool {
    device.supportsFamily(objc2_metal::MTLGPUFamily::Apple8)
}

pub fn new_command_queue(device: &Device) -> Result<Queue, MetalError> {
    device
        .newCommandQueue()
        .ok_or_else(|| MetalError::unavailable("newCommandQueue returned nil"))
}

pub fn new_buffer_with_length(device: &Device, length: usize) -> Result<Buffer, MetalError> {
    if length == 0 {
        return Err(MetalError::invalid("zero-length MTLBuffer"));
    }
    device
        .newBufferWithLength_options(length as NSUInteger, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| MetalError::unavailable("newBufferWithLength returned nil"))
}

pub fn new_buffer_with_bytes(device: &Device, bytes: &[u8]) -> Result<Buffer, MetalError> {
    if bytes.is_empty() {
        return Err(MetalError::invalid("empty MTLBuffer bytes"));
    }
    // SAFETY: `bytes` outlives this call; newBufferWithBytes copies the
    // data into the buffer synchronously (unlike newBufferWithBytesNoCopy).
    let ptr = NonNull::new(bytes.as_ptr().cast_mut() as *mut c_void).expect("non-empty slice");
    let result = unsafe {
        device.newBufferWithBytes_length_options(
            ptr,
            bytes.len() as NSUInteger,
            MTLResourceOptions::StorageModeShared,
        )
    };
    result.ok_or_else(|| MetalError::unavailable("newBufferWithBytes returned nil"))
}

pub fn buffer_length(buffer: &Buffer) -> usize {
    buffer.length()
}

/// Copy `src` into the buffer's shared contents at `offset`.
pub fn buffer_write(buffer: &Buffer, src: &[u8], offset: usize) -> Result<(), MetalError> {
    if offset + src.len() > buffer_length(buffer) {
        return Err(MetalError::invalid("buffer_write out of bounds"));
    }
    // SAFETY: StorageModeShared buffers are CPU/GPU visible; the caller
    // guarantees no GPU work is in flight on this buffer (dispatches are
    // synchronous in this crate's safe layer).
    unsafe {
        let dst = buffer.contents().as_ptr().cast::<u8>().add(offset);
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
    Ok(())
}

/// Fill `nbytes` of `buffer`'s shared contents at offset 0 directly from
/// `file` at absolute `file_offset`, in 1 MiB `pread` chunks. No host
/// `Vec` staging: the file bytes land once, in the final `MTLBuffer`.
/// The buffer's length must be >= `nbytes` (callers page-round it).
#[cfg(target_os = "macos")]
pub fn buffer_fill_from_file(
    buffer: &Buffer,
    file: &std::fs::File,
    file_offset: u64,
    nbytes: u64,
) -> Result<(), MetalError> {
    use std::os::unix::fs::FileExt;
    if nbytes > buffer_length(buffer) as u64 {
        return Err(MetalError::invalid(
            "buffer_fill_from_file: nbytes > buffer length",
        ));
    }
    // SAFETY: StorageModeShared buffers are CPU/GPU visible; the caller
    // guarantees no GPU work is in flight on this buffer (dispatches are
    // synchronous in this crate's safe layer).
    let dst_base = buffer.contents().as_ptr().cast::<u8>();
    let mut done = 0u64;
    while done < nbytes {
        let want = (nbytes - done).min(1 << 20);
        // SAFETY: dst_base + done + want is within buffer_length (checked
        // above); read_at never writes past `want` bytes.
        let dst =
            unsafe { std::slice::from_raw_parts_mut(dst_base.add(done as usize), want as usize) };
        let mut got = 0usize;
        while got < want as usize {
            match file.read_at(&mut dst[got..], file_offset + done + got as u64) {
                Ok(0) => {
                    return Err(MetalError::invalid(format!(
                        "buffer_fill_from_file: EOF at {} (wanted {nbytes} bytes)",
                        file_offset + done + got as u64
                    )));
                }
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => {
                    return Err(MetalError::invalid(format!(
                        "buffer_fill_from_file: read_at at {}: {e}",
                        file_offset + done + got as u64
                    )));
                }
            }
        }
        done += want;
    }
    Ok(())
}

/// Copy the buffer's shared contents at `offset` into `dst`.
pub fn buffer_read(buffer: &Buffer, dst: &mut [u8], offset: usize) -> Result<(), MetalError> {
    if offset + dst.len() > buffer_length(buffer) {
        return Err(MetalError::invalid("buffer_read out of bounds"));
    }
    // SAFETY: as buffer_write; contents pointer is valid for buffer_length.
    unsafe {
        let src = buffer.contents().as_ptr().cast::<u8>().add(offset);
        std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
    }
    Ok(())
}

pub fn new_library_with_data(device: &Device, data: &[u8]) -> Result<Library, MetalError> {
    let dispatch_data = DispatchData::from_bytes(data);
    device
        .newLibraryWithData_error(&dispatch_data)
        .map_err(|e| {
            MetalError::unavailable(format!("newLibraryWithData: {}", ns_error_detail(&e)))
        })
}

pub fn library_function(library: &Library, name: &str) -> Result<Function, MetalError> {
    let ns_name = NSString::from_str(name);
    library
        .newFunctionWithName(&ns_name)
        .ok_or_else(|| MetalError::unavailable(format!("library has no function `{name}`")))
}

pub fn new_compute_pipeline_state(device: &Device, function: &Function) -> Result<Pso, MetalError> {
    device
        .newComputePipelineStateWithFunction_error(function)
        .map_err(|e| {
            MetalError::unavailable(format!("newComputePipelineState: {}", ns_error_detail(&e)))
        })
}

/// Create an `MTLResidencySet` (macOS 15+ / Metal 3.2). `initial_capacity`
/// is a hint for the number of allocations to be added.
pub fn new_residency_set(
    device: &Device,
    initial_capacity: usize,
) -> Result<ResidencySet, MetalError> {
    let desc = MTLResidencySetDescriptor::new();
    // SAFETY: `setInitialCapacity` is marked unsafe by objc2 because the
    // runtime does not bounds-check the hint; a plain `usize` count is a
    // valid hint.
    unsafe {
        desc.setInitialCapacity(initial_capacity as NSUInteger);
    }
    device
        .newResidencySetWithDescriptor_error(&desc)
        .map_err(|e| {
            MetalError::unavailable(format!(
                "newResidencySetWithDescriptor: {}",
                ns_error_detail(&e)
            ))
        })
}

/// Add one buffer's allocation to a (not yet committed) residency set.
/// `MTLBuffer` conforms to `MTLAllocation` via `MTLResource`.
pub fn residency_set_add_buffer(set: &ResidencySet, buffer: &Buffer) {
    // `MTLBuffer` conforms to `MTLAllocation` via `MTLResource`; `as_ref`
    // reinterprets the same object as the supertrait protocol object.
    let allocation: &ProtocolObject<dyn objc2_metal::MTLAllocation> = buffer.as_ref();
    set.addAllocation(allocation);
}

pub fn residency_set_commit(set: &ResidencySet) {
    set.commit();
}

pub fn residency_set_request_residency(set: &ResidencySet) {
    set.requestResidency();
}

pub fn residency_set_allocated_size(set: &ResidencySet) -> u64 {
    set.allocatedSize()
}

/// Attach a residency set to a command queue so its allocations stay
/// resident during execution of every command buffer committed to it.
pub fn queue_add_residency_set(queue: &Queue, set: &ResidencySet) {
    queue.addResidencySet(set);
}

pub fn new_event(device: &Device) -> Result<Event, MetalError> {
    device
        .newSharedEvent()
        .ok_or_else(|| MetalError::unavailable("newSharedEvent returned nil"))
}

pub fn event_signaled_value(event: &Event) -> u64 {
    event.signaledValue()
}

pub fn new_command_buffer(queue: &Queue) -> Result<CmdBuf, MetalError> {
    queue
        .commandBuffer()
        .ok_or_else(|| MetalError::unavailable("commandBuffer returned nil"))
}

pub fn new_compute_encoder(cb: &CmdBuf) -> Result<Encoder, MetalError> {
    cb.computeCommandEncoder()
        .ok_or_else(|| MetalError::unavailable("computeCommandEncoder returned nil"))
}

pub fn encoder_set_pso(encoder: &Encoder, pso: &Pso) {
    encoder.setComputePipelineState(pso);
}

pub fn encoder_set_buffer(encoder: &Encoder, buffer: &Buffer, offset: usize, index: usize) {
    // SAFETY: buffer is a live Retained object held by the caller for the
    // duration of encoding; offset/index are bounds-checked by callers.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(buffer), offset as NSUInteger, index as NSUInteger);
    }
}

pub fn encoder_set_bytes(encoder: &Encoder, bytes: &[u8], index: usize) {
    // SAFETY: `bytes` outlives the encoding call (params are stack values
    // in the safe layer); setBytes copies synchronously.
    let ptr = NonNull::new(bytes.as_ptr().cast_mut() as *mut c_void).expect("non-empty params");
    unsafe {
        encoder.setBytes_length_atIndex(ptr, bytes.len() as NSUInteger, index as NSUInteger);
    }
}

pub fn encoder_dispatch_threads(
    encoder: &Encoder,
    grid: (usize, usize, usize),
    per_threadgroup: (usize, usize, usize),
) {
    encoder.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: grid.0,
            height: grid.1,
            depth: grid.2,
        },
        MTLSize {
            width: per_threadgroup.0,
            height: per_threadgroup.1,
            depth: per_threadgroup.2,
        },
    );
}

pub fn encoder_end(encoder: &Encoder) {
    encoder.endEncoding();
}

pub fn cb_commit(cb: &CmdBuf) {
    cb.commit();
}

pub fn cb_wait_until_completed(cb: &CmdBuf) -> Result<(), MetalError> {
    cb.waitUntilCompleted();
    if cb.status() == MTLCommandBufferStatus::Error {
        let detail = cb
            .error()
            .map(|e| ns_error_detail(&e))
            .unwrap_or_else(|| "unknown error".to_string());
        return Err(MetalError::CommandBuffer { detail });
    }
    Ok(())
}

pub fn cb_encode_signal_event(cb: &CmdBuf, event: &Event, value: u64) {
    cb.encodeSignalEvent_value(event.as_ref(), value);
}

pub fn cb_encode_wait_for_event(cb: &CmdBuf, event: &Event, value: u64) {
    cb.encodeWaitForEvent_value(event.as_ref(), value);
}

// ------------------------------------------------- Darwin phys_footprint
// Isolated Mach FFI. TASK_VM_INFO (flavor 22) carries `phys_footprint`
// as its 20th field (see <mach/task_info.h>). The struct is mirrored
// exactly: all fields are mach_vm_size_t (u64 on arm64) except
// region_count (integer_t, i32).
#[repr(C)]
#[derive(Default)]
struct TaskVmInfo {
    virtual_size: u64,
    region_count: i32,
    page_size: i32, // integer_t, not mach_vm_size_t (offsetof(phys_footprint) == 144)
    resident_size: u64,
    resident_size_peak: u64,
    device: u64,
    device_peak: u64,
    internal: u64,
    internal_peak: u64,
    external: u64,
    external_peak: u64,
    reusable: u64,
    reusable_peak: u64,
    purgeable_volatile_pmap: u64,
    purgeable_volatile_resident: u64,
    purgeable_volatile_virtual: u64,
    compressed: u64,
    compressed_peak: u64,
    compressed_lifetime: u64,
    phys_footprint: u64,
}

extern "C" {
    fn mach_task_self() -> u32;
    fn task_info(target_task: u32, flavor: u32, info: *mut c_void, count: *mut u32) -> i32;
}

/// Process `phys_footprint` in bytes, or None if the Mach query fails.
pub fn phys_footprint_bytes() -> Option<u64> {
    let mut info = TaskVmInfo::default();
    let mut count = (std::mem::size_of::<TaskVmInfo>() / std::mem::size_of::<u32>()) as u32;
    // SAFETY: `info` is a valid, sufficiently large output buffer and
    // `count` is set to its capacity in natural_t units, per the
    // task_info contract. mach_task_self() returns the current task.
    let kr = unsafe {
        task_info(
            mach_task_self(),
            22, // TASK_VM_INFO
            &mut info as *mut TaskVmInfo as *mut c_void,
            &mut count,
        )
    };
    if kr != 0 {
        return None;
    }
    Some(info.phys_footprint)
}
