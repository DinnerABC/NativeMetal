// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Scoped, owned sparse storage. An exclusive backend borrow keeps the
//! address space stable. No outstanding submission may reference this range.
use super::*;

pub struct SparseRange<'a, T: XnuAdrenoTransport> {
    backend: &'a mut XnuAdrenoBackend<T>,
    base: u64,
    size: u64,
    page: u64,
    // Allocated only for resident slots, independent of virtual size.
    live: BTreeMap<u64, u64>,
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {
    pub fn reserve_sparse(
        &mut self,
        pages: u64,
        page: u64,
    ) -> Result<SparseRange<'_, T>, XnuAdrenoError> {
        if pages == 0 || !matches!(page, 16384 | 65536 | 262144) {
            return Err(XnuAdrenoError::InvalidArgument("invalid sparse extent"));
        }
        let size = pages
            .checked_mul(page)
            .ok_or(XnuAdrenoError::VaSpaceExhausted)?;
        let base = self.alloc_iova(size, page)?;
        Ok(SparseRange {
            backend: self,
            base,
            size,
            page,
            live: BTreeMap::new(),
        })
    }
}

impl<T: XnuAdrenoTransport> SparseRange<'_, T> {
    pub fn base(&self) -> u64 {
        self.base
    }
    pub fn resident_bytes(&self) -> u64 {
        self.live.len() as u64 * self.page
    }

    pub fn bind(&mut self, slot: u64) -> Result<u64, XnuAdrenoError> {
        if slot >= self.size / self.page || self.live.contains_key(&slot) {
            return Err(XnuAdrenoError::InvalidArgument(
                "invalid or occupied sparse slot",
            ));
        }
        let va = self.base + slot * self.page;
        let alloc = NativeAdrenoAbiBoAlloc {
            bytes: self.page,
            align_log2: self.page.trailing_zeros(),
            contiguous: 0,
        };
        let mut bo = NativeAdrenoAbiBoAllocReply::default();
        self.backend.transport.call_tunnel(
            method::BO_ALLOC,
            as_bytes(&alloc),
            as_bytes_mut(&mut bo),
        )?;
        let coherent = self.backend.owned_is_coherent();
        let map = NativeAdrenoAbiBoMap {
            handle: bo.handle,
            iova: va,
            permissions: map_perm::READ | map_perm::WRITE,
            writeback: u32::from(coherent),
            shareability: if coherent {
                map_perm::SHARE_INNER
            } else {
                map_perm::SHARE_OUTER
            },
            reserved: 0,
        };
        let mut result = NativeAdrenoAbiBoMapReply::default();
        self.live.insert(slot, bo.handle);
        let status = self.backend.transport.call_tunnel(
            method::BO_MAP,
            as_bytes(&map),
            as_bytes_mut(&mut result),
        );
        if status.is_err() || result.iova != va {
            // If rollback fails, keep ownership and refuse slot reuse.
            self.unbind(slot)?;
            status?;
            return Err(XnuAdrenoError::AbiMismatch("sparse IOVA mismatch"));
        }
        Ok(result.iova)
    }

    pub fn unbind(&mut self, slot: u64) -> Result<(), XnuAdrenoError> {
        let &handle = self
            .live
            .get(&slot)
            .ok_or(XnuAdrenoError::InvalidArgument("unbound sparse slot"))?;
        self.backend.transport.call_tunnel(
            method::BO_FREE,
            as_bytes(&NativeAdrenoAbiBoFree { handle }),
            &mut [],
        )?;
        self.live.remove(&slot);
        Ok(())
    }
}

impl<T: XnuAdrenoTransport> Drop for SparseRange<'_, T> {
    fn drop(&mut self) {
        // Return holes immediately. For owned pages only recycle the
        // address after BO_FREE, retaining failed frees in quarantine.
        let mut cursor = self.base;
        for (&slot, &handle) in &self.live {
            let va = self.base + slot * self.page;
            if cursor < va {
                self.backend.iova_alloc.free(cursor, va - cursor);
            }
            self.backend.release_or_quarantine_ib(
                handle,
                None,
                None,
                va,
                self.page,
                self.backend.address_space_generation,
            );
            cursor = va + self.page;
        }
        let end = self.base + self.size;
        if cursor < end {
            self.backend.iova_alloc.free(cursor, end - cursor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::MockXnuTransport;
    #[test]
    fn sparse_rebind_and_failure_ownership() {
        let mut device = XnuAdrenoBackend::new(MockXnuTransport::default(), 1).unwrap();
        let before = device.free_iova_bytes();
        assert!(device.reserve_sparse(u64::MAX, 16384).is_err());
        {
            let mut pages = device.reserve_sparse(3, 16384).unwrap();
            let base = pages.base();
            assert_eq!(pages.bind(2).unwrap(), base + 32768);
            assert_eq!(pages.bind(0).unwrap(), base);
            assert!(pages.bind(2).is_err() && pages.bind(3).is_err());
            pages.backend.transport_mut().fail_method = Some(method::BO_FREE);
            assert!(pages.unbind(0).is_err());
            assert!(pages.bind(0).is_err());
            pages.backend.transport_mut().fail_method = Some(method::BO_MAP);
            assert!(pages.bind(1).is_err());
            assert_eq!(pages.resident_bytes(), 32768);
            pages.backend.transport_mut().fail_method = None;
            pages.unbind(0).unwrap();
            assert_eq!(pages.bind(0).unwrap(), base);
        }
        assert_eq!(device.free_iova_bytes(), before);
    }
}
