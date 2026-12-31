// SPDX-License-Identifier: BSD-2-Clause-Patent
use super::*;

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_placement_alloc(
    dev: *mut NmV2Device,
    heap: u32,
    bytes: u64,
    page: u64,
    out: *mut NmV2ResourceInfo,
) -> i32 {
    guard_ffi(|| {
        let (Some(d), Some(out)) = (unsafe { dev.as_ref() }, unsafe { out.as_mut() }) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_BACKEND;
        };
        g.sync_registry_generation();
        let Ok(desc) = g.backend.placement_alloc(heap != 0, bytes, page) else {
            return NM_V2_ERR_BACKEND;
        };
        if g.registry.register_resource(desc, None, None).is_err() {
            let _ = g.backend.free_bo(desc.token);
            return NM_V2_ERR_NO_RESOURCES;
        }
        *out = NmV2ResourceInfo {
            token_id: desc.token.id,
            token_generation: desc.token.generation,
            token_kind: desc.token.kind,
            token_flags: desc.token.flags,
            gpu_va: desc.gpu_addr.va,
            size_bytes: bytes,
            cpu_ptr: std::ptr::null_mut(),
            coherency_mode: desc.visibility.coherency_mode,
            stride_bytes: desc.stride_bytes,
        };
        NM_V2_OK
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_placement_update(
    dev: *mut NmV2Device,
    dst: *const NmV2ResourceInfo,

    src: *const NmV2ResourceInfo,
    ops: *const [u64; 4],
    count: usize,
    flags: *mut u32,
    n: usize,
) -> i32 {
    guard_ffi(|| {
        let (Some(d), Some(dst)) = (unsafe { dev.as_ref() }, unsafe { dst.as_ref() }) else {
            return NM_V2_ERR_INVALID_ARG;
        };
        let token = |r: &NmV2ResourceInfo| NmResourceToken {
            id: r.token_id,
            generation: r.token_generation,
            kind: r.token_kind,
            flags: r.token_flags,
        };
        let Ok(mut g) = d.inner.lock() else {
            return NM_V2_ERR_BACKEND;
        };
        g.poll_status_page_retire();
        if g.last_completed_fence < g.last_submitted_fence {
            return NM_V2_ERR_TIMEOUT;
        }
        if ops.is_null()
            || flags.is_null()
            || count > isize::MAX as usize / 32
            || n > isize::MAX as usize / 4
        {
            return NM_V2_ERR_INVALID_ARG;
        }
        let ops = unsafe { std::slice::from_raw_parts(ops, count) };
        let flags = unsafe { std::slice::from_raw_parts_mut(flags, n) };
        match g
            .backend
            .placement_batch(token(dst), unsafe { src.as_ref() }.map(token), ops, flags)
        {
            Ok(()) => NM_V2_OK,
            Err(e) => {
                eprintln!("placement update failed: {e:?}");
                NM_V2_ERR_BACKEND
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_placement_bytes(dev: *mut NmV2Device, id: u64) -> u64 {
    let Some(d) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    d.inner
        .lock()
        .map(|g| g.backend.placement_bytes(id))
        .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nm_v2_placement_window(dev: *mut NmV2Device) -> u64 {
    let Some(d) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Ok(mut g) = d.inner.lock() else { return 0 };
    g.backend.placement_window().unwrap_or(0)
}
