// SPDX-License-Identifier: BSD-2-Clause-Patent
#[cfg(target_os = "macos")]
fn main() {
    use backend_xnu_adreno::{transport::iokit::IoKitAdrenoTransport, XnuAdrenoBackend};
    use std::ffi::{c_char, c_void};
    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(port: u32, matching: *mut c_void) -> u32;
        fn IOObjectRelease(object: u32) -> i32;
    }
    let service = [c"NativeAdrenoGpuPublished", c"NativeAdrenoGpu"]
        .iter()
        .map(|name| unsafe { IOServiceGetMatchingService(0, IOServiceMatching(name.as_ptr())) })
        .find(|&port| port != 0)
        .expect("sheng Adreno service");
    let opened = IoKitAdrenoTransport::open(service);
    unsafe {
        IOObjectRelease(service);
    }
    let mut backend = XnuAdrenoBackend::new(opened.unwrap(), 1).unwrap();
    for bytes in [16384, 65536, 262144] {
        let before = backend.free_iova_bytes();
        {
            let mut range = backend.reserve_sparse(4, bytes).unwrap();
            let base = range.base();
            assert_eq!(range.bind(0).unwrap(), base);
            assert_eq!(range.bind(2).unwrap(), base + 2 * bytes);
            assert_eq!(range.resident_bytes(), 2 * bytes);
            range.unbind(0).unwrap();
            assert_eq!(range.resident_bytes(), bytes);
            assert_eq!(range.bind(1).unwrap(), base + bytes);
            assert_eq!(range.bind(0).unwrap(), base);
            range.unbind(2).unwrap();
            range.unbind(0).unwrap();
            range.unbind(1).unwrap();
            assert_eq!(range.resident_bytes(), 0);
        }
        assert_eq!(backend.free_iova_bytes(), before);
        println!("page={bytes} map[0,2] release[0] bind[1,0] release[2,0,1] IOVA restored PASS");
    }
}
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Requires sheng macOS");
}
