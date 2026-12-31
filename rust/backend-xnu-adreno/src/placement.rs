// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Placement buffers reserve VA only. Import each physical tile separately per
//! alias, since one kernel handle cannot own two mappings.
use super::*;
use native_metal_schema::{ImageLayout, PixelFormat, ResourceKind};
use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    sync::Arc,
};
const TILE: u64 = 16384;
type Error = XnuAdrenoError;
const INVALID: Error = Error::InvalidArgument("invalid sparse mapping");
struct Tile(u64);
impl Tile {
    fn layout() -> Layout {
        Layout::from_size_align(TILE as usize, TILE as usize).unwrap()
    }
    fn new() -> Result<Arc<Self>, Error> {
        let p = unsafe { alloc_zeroed(Self::layout()) };
        if p.is_null() {
            return Err(Error::VaSpaceExhausted);
        }
        arm64_clean_invalidate_dcache_range(p, TILE as usize);
        Ok(Arc::new(Self(p as u64)))
    }
}
impl Drop for Tile {
    fn drop(&mut self) {
        unsafe { dealloc(self.0 as *mut u8, Self::layout()) }
    }
}
struct Binding {
    handle: u64,
    tile: Arc<Tile>,
    valid: bool,
}
pub(super) struct Range {
    page: u64,
    bytes: u64,
    heap: bool,
    tiles: BTreeMap<u64, Arc<Tile>>,
    live: BTreeMap<u64, Binding>,
}
// If kernel teardown failed, leaked pinned memory is safer than allocator reuse.
impl Drop for Range {
    fn drop(&mut self) {
        for (_, b) in std::mem::take(&mut self.live) {
            std::mem::forget(b.tile)
        }
    }
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {
    pub fn placement_alloc(
        &mut self,
        heap: bool,
        bytes: u64,
        page: u64,
    ) -> Result<NmResourceDescriptor, Error> {
        if !matches!(page, 16384 | 65536 | 262144) || bytes == 0 || bytes % page != 0 {
            return Err(INVALID);
        }
        let va = self.alloc_iova(bytes, page)?;
        let id = self.next_token_id;
        self.next_token_id += 1;
        let token = NmResourceToken {
            id,
            generation: self.address_space_generation as u32,
            kind: if heap {
                ResourceKind::Heap
            } else {
                ResourceKind::Buffer
            } as u16,
            flags: 0,
        };
        let descriptor = NmResourceDescriptor {
            token,
            gpu_addr: NmGpuAddress {
                va,
                address_space_generation: self.address_space_generation,
                size_bytes: bytes,
                align_bytes: page as u32,
                flags: 0,
            },
            visibility: NmVisibilityContract {
                coherency_mode: CoherencyMode::OwnedCoherent as u32,
                cpu_access_mask: 0,
                gpu_access_mask: 3,
                capability_flags: 0,
            },
            layout: ImageLayout::Linear as u16,
            pixel_format: PixelFormat::None as u16,
            width: bytes as u32,
            height: 1,
            stride_bytes: bytes as u32,
        };
        self.bos.insert(
            id,
            XnuBo {
                token,
                handle: 0,
                iova: va,
                size_bytes: bytes,
                as_generation: self.address_space_generation,
                cpu_ptr: None,
                cpu_token: None,
                is_imported: false,
                descriptor,
            },
        );
        self.placements.insert(
            id,
            Range {
                page,
                bytes,
                heap,
                tiles: BTreeMap::new(),
                live: BTreeMap::new(),
            },
        );
        Ok(descriptor)
    }
    fn placement(&self, t: NmResourceToken) -> Result<&Range, Error> {
        if self
            .bos
            .get(&t.id)
            .is_none_or(|b| b.token != t || b.as_generation != self.address_space_generation)
        {
            return Err(INVALID);
        }
        self.placements.get(&t.id).ok_or(INVALID)
    }
    fn detach(&mut self, id: u64, index: u64) -> Result<(), Error> {
        let Some(b) = self.placements[&id].live.get(&index) else {
            return Ok(());
        };
        self.transport.call_tunnel(
            method::BO_FREE,
            as_bytes(&NativeAdrenoAbiBoFree { handle: b.handle }),
            &mut [],
        )?;
        self.placements.get_mut(&id).unwrap().live.remove(&index);
        Ok(())
    }
    pub(super) fn release_placement(&mut self, t: NmResourceToken) -> Result<(), Error> {
        self.placement(t)?;
        while let Some(&i) = self.placements[&t.id].live.keys().next() {
            self.detach(t.id, i)?;
        }
        self.placements.remove(&t.id);
        let b = self.bos.remove(&t.id).unwrap();
        self.iova_alloc.free(b.iova, b.size_bytes);
        Ok(())
    }
    fn bind_tile(&mut self, id: u64, i: u64, tile: Arc<Tile>) -> Result<(), Error> {
        let va = self.bos[&id].iova + i * TILE;
        let mut reply = NativeAdrenoAbiBoAllocReply::default();
        self.transport.call_tunnel(
            method::BO_IMPORT,
            as_bytes(&NativeAdrenoAbiBoImport {
                address: tile.0,
                bytes: TILE,
            }),
            as_bytes_mut(&mut reply),
        )?;
        let handle = reply.handle;
        self.placements.get_mut(&id).unwrap().live.insert(
            i,
            Binding {
                handle,
                tile,
                valid: false,
            },
        );
        let coherent = self.import_rw_coherent_supported();
        let map = NativeAdrenoAbiBoMap {
            handle,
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
        let status =
            self.transport
                .call_tunnel(method::BO_MAP, as_bytes(&map), as_bytes_mut(&mut result));
        if status.is_err() || result.iova != va {
            self.detach(id, i)?;
            status?;
            return Err(INVALID);
        }
        self.placements
            .get_mut(&id)
            .unwrap()
            .live
            .get_mut(&i)
            .unwrap()
            .valid = true;
        Ok(())
    }
    // Offsets and counts are in destination Metal pages. A heap can back
    // smaller page sizes too, so track ownership at the kernel page granule.
    pub fn placement_update(
        &mut self,
        dst: NmResourceToken,
        start: u64,
        count: u64,
        src: Option<NmResourceToken>,
        offset: u64,
    ) -> Result<(), Error> {
        let d = self.placement(dst)?;
        let p = d.page;
        if d.heap || count == 0 || start.checked_add(count).is_none_or(|n| n > d.bytes / p) {
            return Err(INVALID);
        }
        let scale = p / TILE;
        let mut snapshot = Vec::new();
        if let Some(t) = src {
            let s = self.placement(t)?;
            if (if s.heap { s.page < p } else { s.page != p })
                || offset.checked_add(count).is_none_or(|n| n > s.bytes / p)
            {
                return Err(INVALID);
            }
            let s = self.placements.get_mut(&t.id).unwrap();
            for i in offset * scale..(offset + count) * scale {
                snapshot.push(if s.heap {
                    if let std::collections::btree_map::Entry::Vacant(e) = s.tiles.entry(i) {
                        e.insert(Tile::new()?);
                    }
                    Some(s.tiles[&i].clone())
                } else {
                    match s.live.get(&i) {
                        Some(b) if b.valid => Some(b.tile.clone()),
                        Some(_) => return Err(INVALID),
                        None => None,
                    }
                });
            }
        }
        for n in 0..count * scale {
            let i = start * scale + n;
            self.detach(dst.id, i)?;
            if let Some(Some(tile)) = snapshot.get(n as usize) {
                self.bind_tile(dst.id, i, tile.clone())?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn placement_alias_lifetime() {
        let mut b =
            XnuAdrenoBackend::new(crate::transport::MockXnuTransport::default(), 1).unwrap();
        let free = b.free_iova_bytes();
        let h = b.placement_alloc(true, 65536, 65536).unwrap().token;
        let a = b.placement_alloc(false, 65536, TILE).unwrap().token;
        let d = b.placement_alloc(false, 65536, TILE).unwrap().token;
        assert!(b.placement_update(a, 3, 2, Some(h), 0).is_err());
        b.placement_update(a, 1, 2, Some(h), 2).unwrap();
        b.placement_update(d, 0, 2, Some(a), 1).unwrap();
        assert!(Arc::ptr_eq(
            &b.placements[&a.id].live[&1].tile,
            &b.placements[&d.id].live[&0].tile
        ));
        b.placement_update(a, 1, 2, None, 0).unwrap();
        b.free_bo(h).unwrap();
        assert_eq!(b.placements[&d.id].live.len(), 2);
        b.free_bo(a).unwrap();
        b.free_bo(d).unwrap();
        assert_eq!(free, b.free_iova_bytes());
    }
}

impl<T: XnuAdrenoTransport> XnuAdrenoBackend<T> {
    pub fn placement_bytes(&self, id: u64) -> u64 {
        let Some(r) = self.placements.get(&id) else {
            return 0;
        };
        let n = if r.heap {
            r.tiles.len()
        } else {
            r.live.values().filter(|b| b.valid).count()
        };
        n as u64 * TILE
    }
}
